# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pluggable sleep-mode backends (RFC #34303).

vLLM's sleep/wake-up today is hard-wired to `CuMemAllocator`: the GPU worker
calls `allocator.sleep(...)` / `allocator.wake_up(...)` directly. RFC #34303
proposes additional mechanisms for freeing and restoring GPU state - CUDA
process checkpoint, CRIU, durable snapshot/restore - that share the *dispatch*
(`/sleep` endpoint -> engine -> executor -> worker) but differ in *mechanism*
and in which resources they preserve (NCCL communicators, compiled kernels,
CUDA graphs, survival across process restart).

This module introduces a thin backend abstraction so those mechanisms can be
selected by name without changing the public API. The default `cumem` backend
wraps today's `CuMemAllocator` path 1:1, so existing users see no behavior
change. The factory mirrors `KVConnectorFactory` and lets third-party
backends register through a `vllm.general_plugins` entry point at import time.
"""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config.model import ModelConfig
    from vllm.device_allocator import MemAllocator
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)


class SleepModeBackend(ABC):
    """Interface for a mechanism that frees and restores GPU state.

    A backend owns the *mechanism* of suspend/resume. The dispatch path
    (`/sleep` endpoint -> engine -> executor -> worker) is shared across all
    backends and lives outside this class.
    """

    @abstractmethod
    def suspend(self, discardable: Collection[int] = ()) -> None:
        """Free GPU state, so that `resume` restores it at the same addresses.

        `discardable` holds the storage addresses of the tensors the caller
        rewrites after `resume`, so they need no backup: the parameters not
        selected for preservation at level 2, nothing at level 1. A backend
        doesn't need to know the level. KV cache and workspace scratch are never
        restored.
        """
        raise NotImplementedError

    @abstractmethod
    def resume(self, tags: list[str] | None = None) -> None:
        """Restore previously-suspended GPU state.

        `tags` optionally limits which tagged allocations are restored
        (e.g. `["weights"]` or `["kv_cache"]`).
        """
        raise NotImplementedError

    def allocation_context(
        self,
        tag: str,
        *,
        kv_cache_config: KVCacheConfig | None = None,
    ) -> AbstractContextManager | None:
        """Return the context in which the worker allocates `tag` memory.

        The worker allocates weights (`"weights"`), the KV cache
        (`"kv_cache"`), and other runtime state inside the returned context,
        so a backend can place them in memory it can suspend and restore
        (a pluggable allocator, a memory pool, or memory owned by another
        process). `kv_cache_config` is set for `"kv_cache"`.

        A backend whose context hands back KV memory that already holds valid
        contents should enter
        `vllm.v1.worker.utils.preserve_kv_cache_contents()` inside it, so
        the worker does not zero-fill the cache.

        Returning `None` keeps the worker's default allocation for the tag.
        """
        return None

    def discard(self, tags: tuple[str, ...]) -> None:
        """Discard selected tagged allocations without preserving contents."""
        raise RuntimeError(
            f"Sleep-mode backend {type(self).__name__!r} does not support "
            "selective discard."
        )

    @classmethod
    def is_supported(cls) -> bool:
        """Whether this backend can run on the current platform/driver."""
        return True

    @classmethod
    def requires_cumem_allocator(cls) -> bool:
        """If True, enabling sleep mode with this backend enables the cumem
        allocator. A backend that places memory through
        `allocation_context` itself can return False."""
        return True

    @classmethod
    def preserves_kv_cache(cls, level: int = 1) -> bool:
        """If True, KV cache contents survive `suspend(level)` and
        `resume` bit-exact, so the engine may keep its prefix cache (block
        hashes and free-block metadata) across sleep instead of resetting it.

        A backend that unmaps or discards KV memory must return False. Backends
        that keep KV memory mapped, back it with memory owned outside the
        process, or offload and restore it can return True.
        """
        return False


class CuMemBackend(SleepModeBackend):
    """Default backend.

    Wraps the platform sleep-mode allocator, `CuMemAllocator` on CUDA and
    `XpuMemAllocator` on XPU. Suspend offloads per allocation between GPU and
    host, with NCCL buffers left untouched (they are outside the allocator pool).
    """

    def _get_allocator(self) -> MemAllocator:
        """Return the platform allocator used by this backend.

        Downstream subclasses may override this method to provide an allocator
        that implements the `MemAllocator` protocol.
        """
        from vllm.device_allocator import get_mem_allocator_instance

        return get_mem_allocator_instance()

    def offload_tags(self, discardable: Collection[int] = ()) -> tuple[str, ...]:
        """Tagged allocations copied to host memory by `suspend(discardable)`;
        every other allocation, and the `discardable` tensors, are discarded."""
        return ("weights", "runtime", "cudagraph")

    def suspend(self, discardable: Collection[int] = ()) -> None:
        self._get_allocator().sleep(self.offload_tags(discardable), discardable)

    def resume(self, tags: list[str] | None = None) -> None:
        self._get_allocator().wake_up(tags)

    def discard(self, tags: tuple[str, ...]) -> None:
        self._get_allocator().discard(tags)


class CuMemOffloadKVBackend(CuMemBackend):
    """`cumem` that also keeps the KV cache across level-1 sleep.

    Level 1 offloads the KV cache to host memory next to the weights and
    restores it on resume, so the engine keeps its prefix cache: requests
    after wake-up reuse cached prefixes instead of recomputing them. This
    costs host memory equal to the KV cache. Level 2 discards the KV cache
    as with `cumem`.
    """

    def offload_tags(self, discardable: Collection[int] = ()) -> tuple[str, ...]:
        tags = super().offload_tags(discardable)
        # Only level 2 discards parameters (and resets the prefix cache), so
        # KV computed with them is stale; level 1 discards nothing.
        if not discardable:
            tags = ("kv_cache", *tags)
        return tags

    @classmethod
    def preserves_kv_cache(cls, level: int = 1) -> bool:
        return level == 1


class SleepModeBackendFactory:
    """Registry and resolver for sleep-mode backends.

    Mirrors `KVConnectorFactory`: lazy module/class registration and a
    built-in registry populated at import time. Third-party backends register
    the same way from a `vllm.general_plugins` entry point.
    """

    _registry: dict[str, Callable[[], type[SleepModeBackend]]] = {}

    @classmethod
    def register_backend(cls, name: str, module_path: str, class_name: str) -> None:
        """Register a backend with a lazy-loading module and class name."""
        if name in cls._registry:
            raise ValueError(f"Sleep-mode backend '{name}' is already registered.")

        def loader() -> type[SleepModeBackend]:
            module = importlib.import_module(module_path)
            return getattr(module, class_name)

        cls._registry[name] = loader

    @classmethod
    def get_backend_class(cls, name: str) -> type[SleepModeBackend]:
        """Resolve a registered backend class by name."""
        if name not in cls._registry:
            available = ", ".join(sorted(cls._registry)) or "<none>"
            raise ValueError(
                f"Unsupported sleep-mode backend '{name}'. "
                f"Registered backends: {available}."
            )
        return cls._registry[name]()

    @classmethod
    def requires_cumem_allocator(cls, name: str) -> bool:
        """Whether the backend registered as `name` needs the cumem
        allocator. Unknown names (e.g. a plugin backend that has not been
        registered yet) conservatively return True."""
        if name not in cls._registry:
            return True
        return cls.get_backend_class(name).requires_cumem_allocator()

    @classmethod
    def create_backend(cls, model_config: ModelConfig) -> SleepModeBackend:
        """Instantiate the backend selected by `model_config`."""
        name = model_config.sleep_mode_backend
        backend_cls = cls.get_backend_class(name)
        if not backend_cls.is_supported():
            raise ValueError(
                f"Sleep-mode backend '{name}' is not supported on this platform."
            )
        logger.info("Using sleep-mode backend: %s", name)
        return backend_cls()


# Register built-in backends here. Registration is lazy: only the module for the
# selected backend is imported. Third-party backends (CUDA checkpoint, CRIU,
# durable snapshot) register the same way through a vllm.general_plugins entry
# point, without changes to vLLM core.
SleepModeBackendFactory.register_backend(
    "cumem",
    "vllm.device_allocator.sleep_mode_backend",
    "CuMemBackend",
)
SleepModeBackendFactory.register_backend(
    "cumem_offload_kv",
    "vllm.device_allocator.sleep_mode_backend",
    "CuMemOffloadKVBackend",
)
