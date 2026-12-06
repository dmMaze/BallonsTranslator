"""Load Koharu's split Qwen-Image 2.1 files into the upstream Python pipeline."""

from pathlib import Path
from weakref import proxy

import gguf
import torch
from accelerate import cpu_offload_with_hook, init_empty_weights
from accelerate.hooks import UserCpuOffloadHook
from diffusers import (
    AutoencoderKLQwenImage21, GGUFQuantizationConfig, QwenImage21Pipeline,
    QwenImage21Transformer2DModel,
)
from diffusers.hooks import apply_group_offloading
from diffusers.models.model_loading_utils import load_gguf_checkpoint
from diffusers.quantizers.gguf.utils import GGUFLinear, GGUFParameter, dequantize_gguf_tensor
from safetensors.torch import load_file
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor


def enable_block_offload(pipe: QwenImage21Pipeline, device: str, blocks: int) -> tuple[UserCpuOffloadHook, ...]:
    """Split CUDA weight transfers without changing the checkpoint or the reference resolution."""
    cuda = torch.device(device)
    if cuda.index is None:
        cuda = torch.device('cuda', torch.cuda.current_device())
    pipe.remove_all_hooks()
    pipe.to('cpu')
    torch.cuda.empty_cache()
    devices = dict(onload_device=cuda, offload_device=torch.device('cpu'), offload_type='block_level')
    # Qwen3-VL reads embed_tokens before calling the language model. Give that
    # embedding its own transfer hook so the token IDs and table share a device.
    apply_group_offloading(
        pipe.text_encoder, **devices, num_blocks_per_group=min(blocks, 4),
        block_modules=['model', 'visual', 'language_model', 'embed_tokens'],
    )
    if blocks == len(pipe.transformer.transformer_blocks):
        # Image editing uses the VAE on both sides of the denoising loop. Keep
        # the whole denoiser resident across steps and hand the GPU back at decode.
        _, denoiser = cpu_offload_with_hook(pipe.transformer, cuda)
        _, vae = cpu_offload_with_hook(pipe.vae, cuda, prev_module_hook=denoiser)
        denoiser.hook.prev_module_hook = proxy(vae)
        return denoiser, vae
    pipe.transformer.enable_group_offload(**devices, num_blocks_per_group=blocks)
    pipe.vae.enable_group_offload(**devices, num_blocks_per_group=blocks)
    return ()


def remove_block_offload(pipe: QwenImage21Pipeline) -> None:
    """Remove transfer hooks and return weights to CPU after a switch or an interrupted edit."""
    pipe.remove_all_hooks()
    for component in (pipe.text_encoder, pipe.transformer, pipe.vae):
        for module in component.modules():
            registry = getattr(module, '_diffusers_hook', None)
            if registry is not None and registry.get_hook('group_offloading') is not None:
                registry.remove_hook('group_offloading', recurse=False)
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
        vae = AutoencoderKLQwenImage21.from_config(AutoencoderKLQwenImage21.load_config(root / 'vae'))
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
