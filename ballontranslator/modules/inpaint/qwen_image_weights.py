"""Load Koharu's split Qwen-Image 2.1 files into the upstream Python pipeline."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar
from weakref import proxy

import gguf
import torch
from accelerate import init_empty_weights
from accelerate.hooks import CpuOffload, UserCpuOffloadHook, add_hook_to_module
from diffusers import (
    AutoencoderKLQwenImage21, GGUFQuantizationConfig, QwenImage21Pipeline,
    QwenImage21Transformer2DModel,
)
from diffusers.hooks import ModelHook, apply_group_offloading
from diffusers.models.model_loading_utils import load_gguf_checkpoint
from diffusers.quantizers.gguf.utils import GGUFLinear, GGUFParameter, dequantize_gguf_tensor
from safetensors.torch import load_file
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

from ballontranslator.utils.logger import logger

if TYPE_CHECKING:
    from diffusers.models.autoencoders.vae import DecoderOutput, DiagonalGaussianDistribution
    from diffusers.models.modeling_outputs import AutoencoderKLOutput

_T = TypeVar('_T')


class _RestoreCpuWeights(ModelHook):
    """Restore immutable parameters before Diffusers offloads a block group's buffers.

    >>> layer = torch.nn.Linear(2, 2)
    >>> hook = _RestoreCpuWeights([layer])
    >>> hook.restore()
    """

    def __init__(self, modules: Iterable[torch.nn.Module], parameters: Iterable[torch.nn.Parameter] = ()) -> None:
        super().__init__()
        # Diffusers changes parameter.data in place. Detach retains the original
        # CPU storage without cloning it. Buffers can change and are not cached.
        # Diffusers can list a top-level parameter both directly and via its module.
        params = chain(parameters, *(module.parameters() for module in modules))
        self.weights = [(p, p.detach()) for p in dict.fromkeys(params)]

    def restore(self) -> None:
        for parameter, cpu_data in self.weights:
            parameter.data = cpu_data

    def post_forward(self, module: torch.nn.Module, output: _T) -> _T:
        self.restore()
        return output


def _reuse_group_weights(component: torch.nn.Module) -> None:
    """Keep Diffusers' grouping, input placement, and buffer transfers intact."""
    for module in component.modules():
        registry = getattr(module, '_diffusers_hook', None)
        if registry is None:
            continue
        hook = registry.get_hook('group_offloading')
        if hook is None or hook.group.offload_leader is not module:
            continue
        group = hook.group
        # Hooks wrap in registration order. Our post-forward must run just
        # before Diffusers calls .to('cpu') on this group's last block.
        restore = _RestoreCpuWeights(group.modules, group.parameters)
        registry.remove_hook('group_offloading', recurse=False)
        registry.register_hook(restore, 'qwen_cpu_weights')
        registry.register_hook(hook, 'group_offloading')


class _QwenVAE(AutoencoderKLQwenImage21):
    """Keep only the active half of the VAE on the GPU across all its tiles.

    >>> _QwenVAE.offload_stages
    False
    """

    offload_stages = False

    def _run_stage(
        self, operation: Callable[[torch.Tensor, bool], _T], sample: torch.Tensor,
        return_dict: bool, *modules: torch.nn.Module,
    ) -> _T:
        if self.offload_stages:
            weights = _RestoreCpuWeights(modules)
            try:
                for module in modules:
                    module.to(sample.device)
                return operation(sample, return_dict)
            except torch.cuda.OutOfMemoryError:
                logger.warning('Qwen VAE ran out of GPU memory. Retrying this stage with one block at a time.')
            finally:
                weights.restore()
                for module in modules:
                    module.cpu()

            # Release the failed tile and traceback before retrying. Keep the
            # smaller groups until placement changes, without rerunning denoising.
            self.clear_cache()
            torch.cuda.empty_cache()
            self.offload_stages = False
            self.enable_group_offload(onload_device=sample.device, num_blocks_per_group=1)
            _reuse_group_weights(self)
        return operation(sample, return_dict)

    def encode(
        self, x: torch.Tensor, return_dict: bool = True,
    ) -> AutoencoderKLOutput | tuple[DiagonalGaussianDistribution]:
        return self._run_stage(super().encode, x, return_dict, self.encoder, self.quant_conv)

    def decode(self, z: torch.Tensor, return_dict: bool = True) -> DecoderOutput | tuple[torch.Tensor]:
        return self._run_stage(super().decode, z, return_dict, self.post_quant_conv, self.decoder)


class _QwenCpuOffload(CpuOffload):
    """Reuse the original CPU storage when Accelerate parks an inference stage.

    >>> layer = torch.nn.Linear(2, 2)
    >>> hook = _QwenCpuOffload(torch.device('cpu'))
    >>> hook.init_hook(layer) is layer
    True
    """

    _weights: dict[str, torch.Tensor] | None = None

    def init_hook(self, module: torch.nn.Module) -> torch.nn.Module:
        # Accelerate calls this on attachment and again on every offload.
        # The weights are immutable. Detach shares their CPU storage even as
        # Module.to replaces parameter data, avoiding a fresh multi-GiB copy.
        if self._weights is None:
            self._weights = {name: p.detach() for name, p in module.named_parameters()}
        else:
            for name, parameter in module.named_parameters():
                parameter.data = self._weights[name]
        # Buffers can change during inference and still need a real transfer.
        return module.cpu()

    def detach_hook(self, module: torch.nn.Module) -> torch.nn.Module:
        # Old stage handles can outlive the placement that owned these views.
        self._weights = None
        return module


def _offload_stage(
    module: torch.nn.Module, device: torch.device, previous: UserCpuOffloadHook | None = None,
) -> UserCpuOffloadHook:
    hook = _QwenCpuOffload(device, previous)
    add_hook_to_module(module, hook)
    return UserCpuOffloadHook(module, hook)


def enable_cuda_offload(pipe: QwenImage21Pipeline, device: str, blocks: int) -> tuple[UserCpuOffloadHook, ...]:
    """Use whole stages by default and split CUDA transfers for explicit block counts."""
    cuda = torch.device(device)
    if cuda.index is None:
        cuda = torch.device('cuda', torch.cuda.current_device())
    pipe.remove_all_hooks()
    pipe.to('cpu')
    torch.cuda.empty_cache()
    if not blocks:
        # Own these hooks across edits. Diffusers reinstalls its standard
        # offload hooks at the end of each call, losing the original storage.
        encoder = _offload_stage(pipe.text_encoder, cuda)
        denoiser = _offload_stage(pipe.transformer, cuda, encoder)
        vae = _offload_stage(pipe.vae, cuda, denoiser)
        return encoder, denoiser, vae

    devices = dict(onload_device=cuda, offload_device=torch.device('cpu'), offload_type='block_level')
    # Qwen3-VL reads embed_tokens before calling the language model. Give that
    # embedding its own transfer hook so the token IDs and table share a device.
    apply_group_offloading(
        pipe.text_encoder, **devices, num_blocks_per_group=min(blocks, 4),
        block_modules=['model', 'visual', 'language_model', 'embed_tokens'],
    )
    _reuse_group_weights(pipe.text_encoder)
    if blocks == len(pipe.transformer.transformer_blocks):
        # Image editing uses the VAE on both sides of the denoising loop. Keep
        # the whole denoiser resident across steps and hand the GPU back at decode.
        denoiser = _offload_stage(pipe.transformer, cuda)
        vae = _offload_stage(pipe.vae, cuda, denoiser)
        denoiser.hook.prev_module_hook = proxy(vae)
        return denoiser, vae
    pipe.transformer.enable_group_offload(**devices, num_blocks_per_group=blocks)
    _reuse_group_weights(pipe.transformer)
    # Diffusers invokes the encoder and decoder once per tile. Keep per-tile
    # splitting at the lowest setting to minimize peak decoder memory.
    if blocks == 1:
        pipe.vae.enable_group_offload(**devices, num_blocks_per_group=1)
        _reuse_group_weights(pipe.vae)
    else:
        pipe.vae.offload_stages = True
    return ()


def remove_block_offload(pipe: QwenImage21Pipeline) -> None:
    """Remove transfer hooks and return weights to CPU after a switch or an interrupted edit."""
    pipe.vae.offload_stages = False
    pipe.remove_all_hooks()
    for component in (pipe.text_encoder, pipe.transformer, pipe.vae):
        for module in component.modules():
            registry = getattr(module, '_diffusers_hook', None)
            if registry is None:
                continue
            registry.remove_hook('group_offloading', recurse=False)
            restore = registry.get_hook('qwen_cpu_weights')
            if restore is not None:
                # Exceptions can skip the last block's post-forward hook.
                restore.restore()
                # Diffusers' forward wrappers form cycles. Release the detached
                # views now, before a resident transfer replaces parameter.data.
                restore.weights.clear()
                registry.remove_hook('qwen_cpu_weights', recurse=False)
        component.to('cpu')
    torch.cuda.empty_cache()


def _load_encoder(root: Path, dtype: torch.dtype) -> Qwen3VLForConditionalGeneration:
    config = Qwen3VLConfig.from_pretrained(root / 'text_encoder', local_files_only=True)
    with init_empty_weights():
        encoder = Qwen3VLForConditionalGeneration(config)
    # Diffusers consumes the decoder hidden states. Projecting every vision and
    # text token to the 151,936-word vocabulary produces unused logits.
    encoder.lm_head = torch.nn.Identity()
    language = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN3VL, config.text_config.num_hidden_layers)
    vision = gguf.get_tensor_name_map(gguf.MODEL_ARCH.MMPROJ, config.vision_config.depth)
    weights = load_gguf_checkpoint(str(root / 'Qwen3VL-8B-Instruct-Q4_K_M.gguf'))
    del weights['output.weight']
    weights.update(load_gguf_checkpoint(str(root / 'mmproj-Qwen3VL-8B-Instruct-F16.gguf')))
    # llama.cpp stores the two temporal slices of the patch convolution separately.
    patch = 'v.patch_embd.weight'
    weights[patch] = torch.stack([weights[patch], weights.pop(patch + '.1')], dim=2)
    for name, param in list(encoder.named_parameters()):
        parent, _, attr = name.rpartition('.')
        module = encoder.get_submodule(parent)
        if name.startswith('model.visual.'):
            source = name.removeprefix('model.')
            if 'deepstack_merger_list.' in name:
                index = int(name.split('.')[3])
                source = name.replace(f'merger_list.{index}.', f'merger_list.{config.vision_config.deepstack_visual_indexes[index]}.')
            elif source.startswith('visual.merger.'):
                source = source.replace('merger.linear_fc1', 'merger.mlp.0').replace('merger.linear_fc2', 'merger.mlp.2').replace('merger.norm', 'merger.ln_q')
            key = vision.get_name(source, try_suffixes=('.weight', '.bias'))
        else:
            source = name.replace('model.language_model.', 'model.')
            key = language.get_name(source, try_suffixes=('.weight',))
        if key not in weights:
            raise ValueError(f'Missing GGUF tensor for {name} ({key})')
        value = weights.pop(key)
        if tuple(getattr(value, 'quant_shape', value.shape)) != tuple(param.shape):
            raise ValueError(f'Unexpected GGUF dimensions for {name} ({key})')
        if isinstance(value, GGUFParameter) and isinstance(module, torch.nn.Linear):
            # Diffusers dequantizes only the active projection during its forward pass.
            with init_empty_weights():
                linear = GGUFLinear(module.in_features, module.out_features, bias=False, compute_dtype=dtype)
            linear.weight = value
            encoder.set_submodule(parent, linear)
        else:
            if isinstance(value, GGUFParameter):
                # Decode the large embedding table in slices to bound peak host memory.
                decoded = torch.empty(param.shape, dtype=dtype)
                for start in range(0, len(decoded), 1024):
                    decoded[start:start + 1024] = dequantize_gguf_tensor(value[start:start + 1024])
                value = decoded
            setattr(module, attr, torch.nn.Parameter(value.to(dtype), requires_grad=False))
    return encoder.eval()


def _vae_key(key: str) -> str:
    """Map Koharu's residual VAE names onto the Diffusers module tree.

    >>> _vae_key('decoder.upsamples.1.upsamples.3.time_conv.weight')
    'decoder.up_blocks.1.upsampler.time_conv.weight'
    """
    if key.startswith(('conv1.', 'conv2.')):
        return key.replace('conv1.', 'quant_conv.').replace('conv2.', 'post_quant_conv.')
    # Match the input convolution before translating internal residual convolutions.
    key = key.replace('.conv1.', '.conv_in.')
    for old, new in (
        ('head.0', 'norm_out'), ('head.2', 'conv_out'),
        ('middle.0', 'mid_block.resnets.0'), ('middle.1', 'mid_block.attentions.0'),
        ('middle.2', 'mid_block.resnets.1'), ('residual.0', 'norm1'),
        ('residual.2', 'conv1'), ('residual.3', 'norm2'), ('residual.6', 'conv2'),
        ('shortcut.', 'conv_shortcut.'),
    ):
        key = key.replace(old, new)
    for direction, sampler_index in (('down', 2), ('up', 3)):
        key = key.replace(f'{direction}samples.', f'{direction}_blocks.', 1)
        key = key.replace(f'{direction}samples.{sampler_index}.', f'{direction}sampler.')
        key = key.replace(f'{direction}samples.', 'resnets.')
    return key


def load_pipeline(root: Path, device: str) -> QwenImage21Pipeline:
    dtype = torch.bfloat16 if device == 'cpu' or device.startswith('cuda') and torch.cuda.is_bf16_supported() else torch.float16
    weights = load_gguf_checkpoint(str(root / 'qwen-image-2.1-turbo-Q4_K_M.gguf'))
    # The GGUF loader wraps even raw BF16 as packed bytes. Linear projections can
    # unpack these, but RMSNorm multiplies its weight directly.
    for name, weight in weights.items():
        if getattr(weight, 'quant_type', None) == gguf.GGMLQuantizationType.BF16:
            weights[name] = weight.as_tensor().view(torch.bfloat16)
    transformer = QwenImage21Transformer2DModel.from_single_file(
        weights, config=str(root), subfolder='transformer',
        quantization_config=GGUFQuantizationConfig(compute_dtype=dtype), dtype=dtype, local_files_only=True,
    )
    with init_empty_weights():
        vae = _QwenVAE.from_config(_QwenVAE.load_config(root / 'vae'))
    # The image VAE stores 2D convolution weights with a singleton time dimension.
    state = {_vae_key(k): v.squeeze(2) if v.ndim == 5 else v
             for k, v in load_file(str(root / 'qwen_image_2.1_vae_bf16.safetensors')).items()}
    vae.load_state_dict(state, assign=True)
    if vae.dtype != dtype:
        vae.to(dtype=dtype)
    vae.enable_tiling(512, 512, 384, 384)
    processor = Qwen3VLProcessor.from_pretrained(root / 'processor', local_files_only=True)
    # Diffusers already snaps reference images to the shared 32px grid. A second
    # resize to the processor's minimum area breaks image-token counts on small crops.
    processor.image_processor.do_resize = False
    return QwenImage21Pipeline.from_pretrained(
        str(root), transformer=transformer, vae=vae.eval(), text_encoder=_load_encoder(root, dtype),
        processor=processor,
        dtype=dtype, local_files_only=True,
    )
