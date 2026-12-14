"""Request-local placement of Qwen weights, also available to the lazy UI."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import NamedTuple


class QwenPlacement(NamedTuple):
    """Keep preparation, retries and all reference windows on one memory policy.

    >>> params = {'low vram mode': {'value': True}, 'gpu blocks': {'value': 4}}
    >>> with QwenPlacement.capture(params).activate():
    ...     params['gpu blocks']['value'] = 32
    ...     QwenPlacement.capture(params).blocks
    4
    >>> QwenPlacement.capture(params).blocks
    32
    >>> QwenPlacement.capture({'low vram mode': False})
    QwenPlacement(low_vram=False, blocks=0)
    """

    low_vram: bool
    blocks: int

    @classmethod
    def capture(cls, params: dict | None) -> QwenPlacement:
        active = _active.get()
        if active is not None:
            return active
        params = params or {}
        low_vram = params.get('low vram mode', True)
        blocks = params.get('gpu blocks', 0)
        return cls(low_vram['value'] if isinstance(low_vram, dict) else low_vram,
                   blocks['value'] if isinstance(blocks, dict) else blocks)

    @contextmanager
    def activate(self) -> Iterator[None]:
        token = _active.set(self)
        try:
            yield
        finally:
            _active.reset(token)


_active: ContextVar[QwenPlacement | None] = ContextVar('qwen_placement', default=None)
