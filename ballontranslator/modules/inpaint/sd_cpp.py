"""stable-diffusion.cpp's C API through ctypes, for the Qwen-Image inpaints.

Koharu runs Qwen-Image 2.1 Turbo on stable-diffusion.cpp's ggml build
(https://github.com/koharu-rs/diffusion, header pinned at ``f93d45b``, release
``master-1171-f93d45b``) with the denoiser, the Qwen3-VL text encoder with its
vision projector, and Qwen-Image 2.1's own VAE. This module binds the same C
API so a redraw is the same computation Koharu makes, on the same files:

* ``diffusion_model_path`` — ``qwen-image-2.1-turbo-Q4_K_M.gguf``
* ``llm_path`` — ``Qwen3VL-8B-Instruct-Q4_K_M.gguf``
* ``llm_vision_path`` — ``mmproj-Qwen3VL-8B-Instruct-F16.gguf``
* ``vae_path`` — ``qwen_image_2.1_vae_bf16.safetensors``

Images cross the boundary as ``U8 [C,W,H]`` with the channel dimension first,
that is interleaved RGB, which is how ``sd_tensor_create`` reads them.

Example:
    >>> model = QwenImageModel.load_files('dir')  # doctest: +SKIP
    >>> image = model.generate('remove the text', [window_rgb])  # doctest: +SKIP
"""

from __future__ import annotations

import ctypes
import glob
import os
import sys
import threading
from ctypes import (
    POINTER,
    byref,
    c_bool,
    c_char_p,
    c_double,
    c_float,
    c_int,
    c_int32,
    c_int64,
    c_size_t,
    c_void_p,
)
from typing import List, Optional, Sequence

import numpy as np

from ballontranslator.utils.logger import logger

LIBRARY_NAME = 'stable-diffusion.dll'

STATUS_OK = 0
STATUS_GENERATION_FAILED = 8
STATUS_BUSY = 9
STATUS_CANCELLED = 10

TENSOR_U8 = 1

CANCEL_ALL = 0

# Qwen-Image 2.1's VAE downscales 16x and the transformer patches 2x2, so both
# sides of an output are multiples of 32.
MULTIPLE = 32

# Turbo's ``sample_sigmas`` and the terminal zero diffusers' scheduler appends,
# which set the step count; taken from koharu-ml's qwen_image module.
SIGMAS = (1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0)
STEPS = len(SIGMAS) - 1

LOG_CB = ctypes.CFUNCTYPE(None, c_int, c_char_p, c_void_p)
PROGRESS_CB = ctypes.CFUNCTYPE(None, c_int, c_int, c_float, c_void_p)

_LOG_ERROR = 4
_LOG_WARN = 3

# ctypes keeps a callback alive only while Python holds a reference to it, and
# sd.cpp keeps one log callback per process.
_log_callback = None
_progress_callback = None
_log_sink: List[str] = []
_dll_handles: List[object] = []


class SdCppError(RuntimeError):
    """A stable-diffusion.cpp call that did not return ``SD_STATUS_OK``."""


def _on_log(level: int, text, _data) -> None:
    if not text:
        return
    message = text.decode('utf-8', 'replace').strip()
    if not message:
        return
    if level >= _LOG_WARN:
        _log_sink.append(message)
    if level >= _LOG_ERROR:
        logger.error(f'[sd.cpp] {message}')
    elif level >= _LOG_WARN:
        logger.warning(f'[sd.cpp] {message}')


def _on_progress(step: int, steps: int, _time: float, _data) -> None:
    if steps:
        logger.debug(f'[sd.cpp] step {step}/{steps}')


def _runtime_directories(root: str) -> List[str]:
    """Directories beside the library that carry the DLLs it binds to.

    The CUDA runtime, cuBLAS and cuDNN live in their own subdirectories of a
    stable-diffusion.cpp release folder, and Windows only resolves a dependent
    DLL from the search path, so the library's own folder, every folder under
    it holding a DLL, and NVIDIA's wheels installed in this interpreter are
    added before the library loads.

    Example:
        >>> _runtime_directories('missing-dir')
        []
    """

    found = set()
    if root and os.path.isdir(root):
        found.add(os.path.abspath(root))
        for pattern in ('*.dll', '**/*.dll'):
            for path in glob.glob(os.path.join(root, pattern), recursive=True):
                found.add(os.path.abspath(os.path.dirname(path)))
    for entry in sys.path:
        if not entry.endswith('site-packages') or not os.path.isdir(entry):
            continue
        for path in glob.glob(os.path.join(entry, 'nvidia', '**', '*.dll'), recursive=True):
            found.add(os.path.abspath(os.path.dirname(path)))
    return sorted(found)


def find_library(directory: str) -> Optional[str]:
    """The stable-diffusion library in ``directory``, or below it.

    Example:
        >>> find_library('missing-dir') is None
        True
    """

    if not directory:
        return None
    if directory.lower().endswith('.dll'):
        return directory if os.path.isfile(directory) else None
    direct = os.path.join(directory, LIBRARY_NAME)
    if os.path.isfile(direct):
        return direct
    matches = sorted(glob.glob(os.path.join(directory, '**', LIBRARY_NAME), recursive=True))
    return matches[0] if matches else None


class Bindings:
    """One loaded stable-diffusion.cpp library with its C prototypes.

    Example:
        >>> bindings = Bindings('data/models/sdcpp')  # doctest: +SKIP
        >>> bindings.version()  # doctest: +SKIP
        'master-1171-f93d45b'
    """

    def __init__(self, directory: str) -> None:
        global _log_callback, _progress_callback
        path = find_library(directory)
        if path is None:
            raise SdCppError(
                f'stable-diffusion.cpp not found in "{directory}". Put '
                f'{LIBRARY_NAME} and its CUDA DLLs there.'
            )
        for folder in _runtime_directories(os.path.dirname(path)):
            try:
                _dll_handles.append(os.add_dll_directory(folder))
            except (AttributeError, OSError):
                pass
            os.environ['PATH'] = folder + os.pathsep + os.environ.get('PATH', '')
        self.path = path
        self.lib = ctypes.CDLL(path)
        self._prototypes()
        if _log_callback is None:
            _log_callback = LOG_CB(_on_log)
        self.lib.sd_set_log_callback(_log_callback, None)
        if _progress_callback is None:
            _progress_callback = PROGRESS_CB(_on_progress)
        self.lib.sd_set_progress_callback(_progress_callback, None)

    def _prototypes(self) -> None:
        lib = self.lib
        lib.sd_get_last_error.restype = c_char_p
        lib.sd_get_last_error.argtypes = []

        lib.sd_version.restype = c_char_p
        lib.sd_version.argtypes = []
        lib.sd_commit.restype = c_char_p
        lib.sd_commit.argtypes = []

        lib.sd_list_devices.restype = c_size_t
        lib.sd_list_devices.argtypes = [c_char_p, c_size_t]

        lib.sd_ctx_opt_create.restype = c_void_p
        lib.sd_ctx_opt_create.argtypes = []
        lib.sd_img_gen_opt_create.restype = c_void_p
        lib.sd_img_gen_opt_create.argtypes = []
        lib.sd_opt_free.restype = None
        lib.sd_opt_free.argtypes = [c_void_p]
        lib.sd_opt_set_bool.restype = c_int
        lib.sd_opt_set_bool.argtypes = [c_void_p, c_char_p, c_bool]
        lib.sd_opt_set_int.restype = c_int
        lib.sd_opt_set_int.argtypes = [c_void_p, c_char_p, c_int64]
        lib.sd_opt_set_float.restype = c_int
        lib.sd_opt_set_float.argtypes = [c_void_p, c_char_p, c_double]
        lib.sd_opt_set_string.restype = c_int
        lib.sd_opt_set_string.argtypes = [c_void_p, c_char_p, c_char_p]
        lib.sd_opt_set_floats.restype = c_int
        lib.sd_opt_set_floats.argtypes = [c_void_p, c_char_p, ctypes.POINTER(c_float), c_size_t]
        lib.sd_opt_set_tensors.restype = c_int
        lib.sd_opt_set_tensors.argtypes = [c_void_p, c_char_p, POINTER(c_void_p), c_size_t]

        lib.sd_ctx_create.restype = c_int
        lib.sd_ctx_create.argtypes = [c_void_p, POINTER(c_void_p)]
        lib.sd_ctx_free.restype = None
        lib.sd_ctx_free.argtypes = [c_void_p]
        lib.sd_ctx_supports_image_generation.restype = c_bool
        lib.sd_ctx_supports_image_generation.argtypes = [c_void_p]
        lib.sd_generate_image.restype = c_int
        lib.sd_generate_image.argtypes = [c_void_p, c_void_p, POINTER(c_void_p)]
        lib.sd_cancel_generation.restype = None
        lib.sd_cancel_generation.argtypes = [c_void_p, c_int]

        lib.sd_tensor_create.restype = c_void_p
        lib.sd_tensor_create.argtypes = [c_int32, c_size_t, POINTER(c_int64), c_void_p, c_size_t]
        lib.sd_tensor_free.restype = None
        lib.sd_tensor_free.argtypes = [c_void_p]
        lib.sd_tensor_type.restype = c_int32
        lib.sd_tensor_type.argtypes = [c_void_p]
        lib.sd_tensor_rank.restype = c_size_t
        lib.sd_tensor_rank.argtypes = [c_void_p]
        lib.sd_tensor_dim.restype = c_int64
        lib.sd_tensor_dim.argtypes = [c_void_p, c_size_t]
        lib.sd_tensor_data.restype = c_void_p
        lib.sd_tensor_data.argtypes = [c_void_p]
        lib.sd_tensor_byte_size.restype = c_size_t
        lib.sd_tensor_byte_size.argtypes = [c_void_p]

        lib.sd_result_get_image_count.restype = c_size_t
        lib.sd_result_get_image_count.argtypes = [c_void_p]
        lib.sd_result_get_image.restype = c_void_p
        lib.sd_result_get_image.argtypes = [c_void_p, c_size_t]
        lib.sd_result_free.restype = None
        lib.sd_result_free.argtypes = [c_void_p]

        lib.sd_set_log_callback.restype = None
        lib.sd_set_log_callback.argtypes = [LOG_CB, c_void_p]
        lib.sd_set_progress_callback.restype = None
        lib.sd_set_progress_callback.argtypes = [PROGRESS_CB, c_void_p]

    def version(self) -> str:
        return self.lib.sd_version().decode('utf-8', 'replace')

    def devices(self) -> List[str]:
        """ggml's backend devices, primary first, as ``CUDA0`` and ``CPU``."""

        needed = self.lib.sd_list_devices(None, 0)
        if not needed:
            return []
        buffer = ctypes.create_string_buffer(needed + 1)
        self.lib.sd_list_devices(buffer, needed + 1)
        names = []
        for line in buffer.value.decode('utf-8', 'replace').splitlines():
            name = line.split('\t', 1)[0].strip()
            if name:
                names.append(name)
        return names

    def last_error(self) -> str:
        text = self.lib.sd_get_last_error()
        return text.decode('utf-8', 'replace') if text else ''

    def check(self, status: int, what: str) -> None:
        if status == STATUS_OK:
            return
        logged = '; '.join(_log_sink)
        _log_sink.clear()
        reason = self.last_error() or logged or f'status {status}'
        raise SdCppError(f'{what} failed: {reason}')


class _Options:
    """One ``sd_opt_t``, freed on exit."""

    def __init__(self, bindings: Bindings, pointer) -> None:
        if not pointer:
            raise SdCppError('stable-diffusion.cpp could not create options')
        self.bindings = bindings
        self.pointer = pointer

    def __enter__(self) -> '_Options':
        return self

    def __exit__(self, *_exception) -> None:
        self.bindings.lib.sd_opt_free(self.pointer)

    def bool(self, key: str, value: bool) -> None:
        status = self.bindings.lib.sd_opt_set_bool(self.pointer, key.encode(), bool(value))
        self.bindings.check(status, f'sd_opt_set_bool({key})')

    def int(self, key: str, value) -> None:
        status = self.bindings.lib.sd_opt_set_int(self.pointer, key.encode(), int(value))
        self.bindings.check(status, f'sd_opt_set_int({key})')

    def float(self, key: str, value: float) -> None:
        status = self.bindings.lib.sd_opt_set_float(self.pointer, key.encode(), float(value))
        self.bindings.check(status, f'sd_opt_set_float({key})')

    def string(self, key: str, value: str) -> None:
        status = self.bindings.lib.sd_opt_set_string(
            self.pointer, key.encode(), value.encode('utf-8')
        )
        self.bindings.check(status, f'sd_opt_set_string({key})')

    def floats(self, key: str, values: Sequence[float]) -> None:
        array = (c_float * len(values))(*[float(value) for value in values])
        status = self.bindings.lib.sd_opt_set_floats(
            self.pointer, key.encode(), array, len(values)
        )
        self.bindings.check(status, f'sd_opt_set_floats({key})')

    def tensors(self, key: str, tensors: List[c_void_p]) -> None:
        array = (c_void_p * len(tensors))(*tensors)
        status = self.bindings.lib.sd_opt_set_tensors(
            self.pointer, key.encode(), array, len(tensors)
        )
        self.bindings.check(status, f'sd_opt_set_tensors({key})')


class QwenImageModel:
    """Qwen-Image 2.1 Turbo's components, loaded once and generating per call.

    Example:
        >>> model = QwenImageModel(                   # doctest: +SKIP
        ...     'data/models/sdcpp',
        ...     transformer='...gguf', vae='...safetensors',
        ...     text_encoder='...gguf', vision='...gguf',
        ... )
        >>> model.close()                             # doctest: +SKIP
    """

    def __init__(
        self,
        runtime_dir: str,
        *,
        transformer: str,
        vae: str,
        text_encoder: str,
        vision: str,
        device: Optional[str] = None,
        mmap: bool = True,
        int8: bool = True,
        eager_load: bool = False,
    ) -> None:
        for label, path in (
            ('denoiser', transformer),
            ('VAE', vae),
            ('text encoder', text_encoder),
            ('vision projector', vision),
        ):
            if not os.path.isfile(path):
                raise SdCppError(f'Qwen-Image 2.1 Turbo: {label} not found at "{path}"')
        self.bindings = Bindings(runtime_dir)
        self.runtime_dir = runtime_dir
        self.device = device or self._default_device()
        with _Options(self.bindings, self.bindings.lib.sd_ctx_opt_create()) as options:
            options.string('diffusion_model_path', transformer)
            options.string('llm_path', text_encoder)
            options.string('llm_vision_path', vision)
            options.string('vae_path', vae)
            options.string('backend', self.device)
            options.bool('enable_mmap', mmap)
            if int8:
                options.string('linear_type', 'diffusion=i8')
            # Read the weights in when a generation first needs them, as far as
            # free memory holds, rather than as each step needs them. Koharu
            # turns this on, but its 11 GB of Qwen-Image weights only fit a
            # 12 GB card's VRAM alongside the activations of a lazy load: with
            # eager loading the same card refuses the batch ("RAM graph
            # capacity exceeded", then "cannot initialize model weights").
            options.bool('eager_load', eager_load)
            context = c_void_p()
            status = self.bindings.lib.sd_ctx_create(options.pointer, byref(context))
            self.bindings.check(status, 'sd_ctx_create')
        if not context:
            raise SdCppError('stable-diffusion.cpp returned no context')
        self.context = context
        if not self.bindings.lib.sd_ctx_supports_image_generation(context):
            self.close()
            raise SdCppError('the model at these paths does not generate images')
        self._lock = threading.Lock()

    @classmethod
    def load_files(
        cls, runtime_dir: str, model_dir: str, *, device: Optional[str] = None, **kwargs
    ) -> 'QwenImageModel':
        """A model from the files of ``model_dir``, by their published names.

        Example:
            >>> QwenImageModel.load_files('missing', 'missing')  # doctest: +SKIP
        """

        def find(*patterns: str) -> str:
            for pattern in patterns:
                matches = sorted(glob.glob(os.path.join(model_dir, pattern)))
                if matches:
                    return matches[0]
            raise SdCppError(f'{patterns[0]} not found in "{model_dir}"')

        return cls(
            runtime_dir,
            # By their published names first: other Qwen3-VL files in the same
            # folder are the text encoder, not the denoiser.
            transformer=find(
                'qwen-image-2.1-turbo-*.gguf', 'qwen-image-*-turbo*.gguf', '*turbo*.gguf'
            ),
            vae=find('qwen_image_2.1_vae_*.safetensors', '*vae*.safetensors'),
            text_encoder=find(
                'Qwen3VL-8B-Instruct-Q4_K_M.gguf', 'Qwen3VL-*Q4_K_M.gguf', 'Qwen3VL-*.gguf'
            ),
            vision=find('mmproj-Qwen3VL-*.gguf', 'mmproj*.gguf'),
            device=device,
            **kwargs,
        )

    def _default_device(self) -> str:
        for name in self.bindings.devices():
            if name.upper() != 'CPU':
                return name
        return 'CPU'

    def describe(self) -> str:
        return (
            f'stable-diffusion.cpp {self.bindings.version()} on {self.device} '
            f'({self.bindings.path})'
        )

    def cancel(self) -> None:
        if self.context:
            self.bindings.lib.sd_cancel_generation(self.context, CANCEL_ALL)

    def close(self) -> None:
        context, self.context = getattr(self, 'context', None), None
        if context:
            self.bindings.lib.sd_ctx_free(context)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _tensor(self, image: np.ndarray):
        """``image`` as the ``U8 [C,W,H]`` tensor sd.cpp copies on create."""

        array = np.ascontiguousarray(image, dtype=np.uint8)
        height, width = array.shape[:2]
        shape = (c_int64 * 3)(3, width, height)
        pointer = self.bindings.lib.sd_tensor_create(
            TENSOR_U8, 3, shape, array.ctypes.data_as(c_void_p), array.nbytes
        )
        if not pointer:
            raise SdCppError('sd_tensor_create failed')
        return pointer

    def _read_image(self, tensor) -> np.ndarray:
        kind = self.bindings.lib.sd_tensor_type(tensor)
        rank = self.bindings.lib.sd_tensor_rank(tensor)
        if kind != TENSOR_U8 or rank != 3:
            raise SdCppError('stable-diffusion.cpp returned a tensor that is not an image')
        channels, width, height = (
            int(self.bindings.lib.sd_tensor_dim(tensor, axis)) for axis in range(3)
        )
        pointer = self.bindings.lib.sd_tensor_data(tensor)
        size = int(self.bindings.lib.sd_tensor_byte_size(tensor))
        if not pointer or size != channels * width * height:
            raise SdCppError('stable-diffusion.cpp returned an empty image')
        buffer = (ctypes.c_uint8 * size).from_address(pointer)
        array = np.frombuffer(buffer, dtype=np.uint8).reshape(height, width, channels)
        if channels == 3:
            return np.dstack([array, np.full((height, width, 1), 255, np.uint8)])
        return array.copy()

    def generate(
        self,
        prompt: str,
        references: Sequence[np.ndarray],
        *,
        output_resolution: int = 1024,
        negative_prompt: str = '',
        cfg: float = 1.0,
        seed: int = -1,
        vae_tile: int = 512,
        stop_event: Optional[threading.Event] = None,
    ) -> np.ndarray:
        """``prompt`` drawn conditioned on ``references``, RGBA ``uint8``.

        The output is Qwen-Image 2.1's size for the last reference's shape at
        ``output_resolution`` squared pixels, each side a multiple of 32.
        """

        if not references:
            raise SdCppError('generation needs at least one reference image')
        area = int(output_resolution) ** 2
        last_height, last_width = references[-1].shape[:2]
        width, height = _dimensions(area, last_width, last_height)
        resized = [
            _resize(image, _dimensions(area, image.shape[1], image.shape[0])) for image in references
        ]
        tensors = []
        try:
            with _Options(self.bindings, self.bindings.lib.sd_img_gen_opt_create()) as options:
                for tensor in (self._tensor(image) for image in resized):
                    tensors.append(tensor)
                options.string('prompt', prompt)
                options.string('negative_prompt', negative_prompt)
                options.int('width', width)
                options.int('height', height)
                options.tensors('ref_images', tensors)
                options.float('sample.guidance.txt_cfg', cfg if cfg > 1.0 and negative_prompt else 1.0)
                options.string('sample.method', 'euler')
                options.int('sample.steps', STEPS)
                options.floats('sample.sigmas', SIGMAS)
                options.int('seed', seed)
                options.int('batch_count', 1)
                options.bool('vae_tiling.enabled', True)
                options.int('vae_tiling.tile_size_w', vae_tile)
                options.int('vae_tiling.tile_size_h', vae_tile)
                result = c_void_p()
                with self._lock:
                    _log_sink.clear()
                    watcher = _Watcher(stop_event, self) if stop_event is not None else None
                    try:
                        status = self.bindings.lib.sd_generate_image(
                            self.context, options.pointer, byref(result)
                        )
                    finally:
                        if watcher is not None:
                            watcher.stop()
                if status == STATUS_CANCELLED:
                    raise GenerationCancelled()
                self.bindings.check(status, 'sd_generate_image')
                if not result:
                    raise SdCppError('stable-diffusion.cpp returned no image')
                try:
                    count = int(self.bindings.lib.sd_result_get_image_count(result))
                    if count == 0:
                        raise SdCppError('stable-diffusion.cpp returned no image')
                    return self._read_image(
                        self.bindings.lib.sd_result_get_image(result, 0)
                    )
                finally:
                    self.bindings.lib.sd_result_free(result)
        finally:
            for tensor in tensors:
                self.bindings.lib.sd_tensor_free(tensor)


class GenerationCancelled(RuntimeError):
    """A generation the caller's stop event cancelled."""


class _Watcher(threading.Thread):
    """Stops a generation when the caller's stop event fires."""

    def __init__(self, event: threading.Event, model: QwenImageModel) -> None:
        super().__init__(daemon=True)
        self.event = event
        self.model = model
        self.finished = threading.Event()
        self.start()

    def run(self) -> None:
        while not self.finished.wait(0.1):
            if self.event.is_set():
                self.model.cancel()
                return

    def stop(self) -> None:
        self.finished.set()


def _dimensions(area: int, width: int, height: int) -> tuple:
    """``area`` at ``width:height``, each side a multiple of 32, ties to even."""

    ratio = width / height
    across = (area * ratio) ** 0.5
    down = across / ratio
    return (
        max(MULTIPLE, _round_side(across)),
        max(MULTIPLE, _round_side(down)),
    )


def _round_side(side: float) -> int:
    return int(round(side / MULTIPLE)) * MULTIPLE


def _resize(image: np.ndarray, size: tuple) -> np.ndarray:
    """``image`` at ``size`` as a PIL Lanczos resize, diffusers' own filter."""

    from PIL import Image

    height, width = image.shape[:2]
    if (width, height) == tuple(size):
        return image
    resized = Image.fromarray(np.ascontiguousarray(image, dtype=np.uint8)).convert('RGB')
    return np.array(resized.resize(tuple(size), Image.Resampling.LANCZOS))
