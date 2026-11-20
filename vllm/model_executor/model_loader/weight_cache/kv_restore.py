# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV restore through the weight cache daemon.

With `--load-format ipc_cache --model-loader-extra-config '{"kv_restore":
true}'` an engine keeps its KV cache, and its prefix cache, across restarts
of the engine process, as long as the `vllm preload` daemon keeps running:

- Each worker allocates its KV cache as one shareable CUDA VMM allocation
  (POSIX fd) and deposits the fd with its GPU's daemon over a persistent
  *KV session*. The open session is the writer lease. The daemon holds only
  the fd, which keeps the memory alive after the engine exits.
- The scheduler streams its prefix-cache directory to the daemon of worker 0:
  a block is committed only once the step that wrote it has completed, and an
  evicted block is retracted before its memory can be rewritten.
- A restarted engine whose KV layout matches attaches to the same memory
  (no zero-fill) and imports the directory into its prefix cache.

Only one engine at a time holds a pool; a second one runs without restore.
"""

import hashlib
import os
import socket
import threading
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.model_loader.weight_cache.ipc_backends.serial_utils import (
    SharedFileDescriptor,
    recv_msg,
    send_msg,
)
from vllm.model_executor.model_loader.weight_cache.ipc_backends.vmm_ipc import (
    VmmAllocation,
)
from vllm.model_executor.model_loader.weight_cache.protocol import WeightCacheKey
from vllm.v1.core.block_pool import BlockPool

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

KV_RESTORE_BLOCK_POOL = (
    "vllm.model_executor.model_loader.weight_cache.kv_restore.KVRestoreBlockPool"
)


def kv_restore_enabled(vllm_config: "VllmConfig") -> bool:
    load_config = vllm_config.load_config
    extra = load_config.model_loader_extra_config or {}
    return load_config.load_format == "ipc_cache" and bool(extra.get("kv_restore"))


def _digest(parts: Any) -> str:
    return hashlib.sha256(repr(parts).encode()).hexdigest()


def kv_layout_key(
    kv_cache_config: "KVCacheConfig", nbytes: int, vllm_config: "VllmConfig"
) -> str:
    """Everything that must match for a worker to reuse KV bytes as-is: the
    weights, as the weight cache fingerprints them (checkpoint, revision,
    quantization, RoPE, KV cache dtype, vLLM version, parallel layout, ...),
    and the KV cache layout."""
    from vllm.distributed import get_dp_group, get_pp_group, get_tp_group

    cache_config = vllm_config.cache_config
    parallel_config = vllm_config.parallel_config
    tp, pp, dp = get_tp_group(), get_pp_group(), get_dp_group()
    weights = WeightCacheKey.from_model_config(
        vllm_config.model_config,
        cache_config=cache_config,
        tp_size=tp.world_size,
        tp_rank=tp.rank_in_group,
        pp_size=pp.world_size,
        pp_rank=pp.rank_in_group,
        dp_size=dp.world_size,
        dp_rank=dp.rank_in_group,
        enable_expert_parallel=parallel_config.enable_expert_parallel,
        expert_placement_strategy=parallel_config.expert_placement_strategy,
        kernel_config=vllm_config.kernel_config,
    )
    return _digest(
        (
            weights,
            cache_config.get_resolved_kv_cache_layout(),
            nbytes,
            kv_cache_config.num_blocks,
            [(t.size, tuple(t.layers)) for t in kv_cache_config.kv_cache_tensors],
            [
                (
                    tuple(g.layer_names),
                    repr(tuple(g.kv_cache_specs.values())),
                    repr(g.manager_config),
                    g.block_size,
                )
                for g in kv_cache_config.kv_cache_groups
            ],
        )
    )


# --------------------------------------------------------------------------
# Daemon side
# --------------------------------------------------------------------------


@dataclass
class _Pool:
    key: str
    fds: list[int]
    size: int
    nbytes: int
    num_blocks: int
    generation: str = field(default_factory=lambda: uuid.uuid4().hex)
    holder: object | None = None


@dataclass
class _Directory:
    key: str
    generations: tuple[str, ...]
    # block_id -> (block hash, num tokens covered)
    entries: dict[int, tuple[bytes, int | None]] = field(default_factory=dict)
    holder: object | None = None


class KVRestoreStore:
    """The daemon's KV state: at most one pool (this GPU's KV memory, held as
    fds) and one prefix directory (kept by the daemon of worker 0)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.pool: _Pool | None = None
        self.directory: _Directory | None = None

    # -- requests ---------------------------------------------------------

    def probe(self) -> dict | None:
        with self._lock:
            pool = self.pool
            if pool is None:
                return None
            return {
                "num_blocks": pool.num_blocks,
                "nbytes": pool.nbytes,
                "size": pool.size,
                "busy": pool.holder is not None,
            }

    def attach(self, holder: object, key: str) -> tuple[str, _Pool | None]:
        """`("restore", pool)`, `("fresh", None)` or `("busy", None)`."""
        with self._lock:
            pool = self.pool
            if pool is not None and pool.holder is not None:
                return "busy", None
            if pool is not None and pool.key == key:
                pool.holder = holder
                return "restore", pool
            self._drop_pool_locked()
            return "fresh", None

    def deposit(
        self,
        holder: object,
        key: str,
        fds: list[int],
        size: int,
        nbytes: int,
        num_blocks: int,
    ) -> _Pool:
        with self._lock:
            self._drop_pool_locked()
            self.pool = _Pool(key, fds, size, nbytes, num_blocks, holder=holder)
            return self.pool

    def drop(self, force: bool = False) -> tuple[str, bool]:
        """Forget the retained pool and prefix directory: `("ok", dropped)`,
        or `("busy", False)` while an engine holds either, unless `force`.

        Closing the daemon's fds frees the GPU memory once no engine maps it.
        A forced drop under a live engine leaves that engine its own mapping
        (freed when it exits) but cuts it off: its later reports are ignored.
        """
        with self._lock:
            held = (self.pool is not None and self.pool.holder is not None) or (
                self.directory is not None and self.directory.holder is not None
            )
            if held and not force:
                return "busy", False
            dropped = self.pool is not None or self.directory is not None
            self._drop_pool_locked()
            return "ok", dropped

    def release(self, holder: object) -> None:
        with self._lock:
            if self.pool is not None and self.pool.holder is holder:
                self.pool.holder = None
            if self.directory is not None and self.directory.holder is holder:
                self.directory.holder = None

    def open_directory(
        self, holder: object, key: str, generations: tuple[str, ...]
    ) -> list[tuple[int, bytes, int | None]] | None:
        """Entries to import, or None if another scheduler holds it."""
        with self._lock:
            d = self.directory
            if d is not None and d.holder is not None:
                return None
            if d is None or d.key != key or d.generations != generations:
                d = self.directory = _Directory(key, generations)
            d.holder = holder
            return [(bid, h, n) for bid, (h, n) in d.entries.items()]

    def apply(self, holder: object, msg: dict) -> None:
        with self._lock:
            d = self.directory
            if d is None or d.holder is not holder:
                return
            op = msg.get("op")
            if op == "commit":
                for block_id, block_hash, num_tokens in msg["blocks"]:
                    d.entries[block_id] = (block_hash, num_tokens)
            elif op == "evict":
                for block_id in msg["block_ids"]:
                    d.entries.pop(block_id, None)
            elif op == "clear":
                d.entries.clear()

    def _drop_pool_locked(self) -> None:
        if self.pool is not None:
            for fd in self.pool.fds:
                os.close(fd)
            self.pool = None
        self.directory = None


def handle_kv_request(
    store: KVRestoreStore, conn: socket.socket, request: dict
) -> bool:
    """Serve one `kv_*` request of the weight cache daemon; False if `request`
    is not one."""
    cmd = request.get("cmd")
    if cmd in ("kv_attach", "kv_directory"):
        # A persistent session: the open connection is the lease, so it runs
        # on its own thread with its own copy of the socket.
        threading.Thread(
            target=serve_kv_session,
            args=(store, conn.dup(), request),
            name=f"vllm-kv-session-{cmd}",
            daemon=True,
        ).start()
    elif cmd == "kv_probe":
        send_msg(conn, {"status": "ok", "pool": store.probe()})
    elif cmd == "kv_drop":
        status, dropped = store.drop(bool(request.get("force")))
        send_msg(conn, {"status": status, "dropped": dropped})
    else:
        return False
    return True


def serve_kv_session(store: KVRestoreStore, conn: socket.socket, first: dict) -> None:
    """Run one persistent KV session (`kv_attach` or `kv_directory`) on
    its own thread; the open connection is the lease."""
    holder = object()
    try:
        if first["cmd"] == "kv_attach":
            status, pool = store.attach(holder, first["key"])
            if status == "restore":
                assert pool is not None
                send_msg(
                    conn,
                    {
                        "status": "restore",
                        "generation": pool.generation,
                        "size": pool.size,
                        "fds": [SharedFileDescriptor(os.dup(fd)) for fd in pool.fds],
                    },
                )
            elif status == "busy":
                send_msg(conn, {"status": "busy"})
                return
            else:
                send_msg(conn, {"status": "fresh"})
                deposit = recv_msg(conn)
                if deposit.get("cmd") != "kv_deposit":
                    return
                fds = [os.dup(d.fileno()) for d in deposit["fds"]]
                for d in deposit["fds"]:
                    d.close()
                pool = store.deposit(
                    holder,
                    first["key"],
                    fds,
                    deposit["size"],
                    first["nbytes"],
                    first["num_blocks"],
                )
                send_msg(conn, {"status": "ok", "generation": pool.generation})
            # Hold the lease until the engine goes away.
            while conn.recv(4096):
                pass
        elif first["cmd"] == "kv_directory":
            entries = store.open_directory(
                holder, first["key"], tuple(first["generations"])
            )
            if entries is None:
                send_msg(conn, {"status": "busy"})
                return
            send_msg(conn, {"status": "ok", "entries": entries})
            while True:
                store.apply(holder, recv_msg(conn))
    except (ConnectionError, EOFError, OSError):
        pass
    finally:
        store.release(holder)
        conn.close()


# --------------------------------------------------------------------------
# Worker side
# --------------------------------------------------------------------------


class KVRestoreClient:
    """A worker's KV session with its GPU's daemon."""

    def __init__(self, socket_path: str, timeout: float = 60.0):
        self.socket_path = socket_path
        self.timeout = timeout
        self.session: socket.socket | None = None
        self.allocation: VmmAllocation | None = None
        self.restored = False
        self.generation: str | None = None

    def _connect(self) -> socket.socket:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self.socket_path)
        return sock

    def probe(self) -> dict | None:
        try:
            with self._connect() as sock:
                send_msg(sock, {"cmd": "kv_probe"})
                return recv_msg(sock).get("pool")
        except OSError as e:
            logger.warning("KV restore: cannot reach the daemon (%s)", e)
            return None

    def attach(
        self, key: str, nbytes: int, num_blocks: int, device: torch.device
    ) -> torch.Tensor | None:
        """Return the KV backing buffer (restored or fresh), or None to let the
        engine allocate it normally (daemon busy or unreachable)."""
        try:
            sock = self._connect()
        except OSError as e:
            logger.warning("KV restore: cannot reach the daemon (%s)", e)
            return None
        device_index = device.index if device.index is not None else 0
        send_msg(
            sock,
            {
                "cmd": "kv_attach",
                "key": key,
                "nbytes": nbytes,
                "num_blocks": num_blocks,
            },
        )
        reply = recv_msg(sock)
        if reply["status"] == "busy":
            sock.close()
            logger.warning(
                "KV restore: another engine holds this GPU's KV pool; "
                "starting without restore"
            )
            return None
        if reply["status"] == "restore":
            fds = reply["fds"]
            try:
                allocation = VmmAllocation(reply["size"], device_index, fds[0])
            finally:
                for fd in fds:
                    fd.close()
            self.restored = True
            self.generation = reply["generation"]
        else:
            allocation = VmmAllocation(nbytes, device_index)
            allocation.tensor().zero_()
            torch.accelerator.synchronize(device_index)
            assert allocation.fd is not None
            send_msg(
                sock,
                {"cmd": "kv_deposit", "size": allocation.size, "fds": [allocation.fd]},
            )
            self.generation = recv_msg(sock)["generation"]
        sock.settimeout(None)
        self.session = sock
        self.allocation = allocation
        logger.info(
            "KV restore: %s KV cache (%.2f GiB) in a daemon-held allocation",
            "re-attached the previous" if self.restored else "allocated a new",
            nbytes / (1 << 30),
        )
        return allocation.tensor()[:nbytes].view(torch.int8)

    def status(self) -> dict:
        return {
            "socket_path": self.socket_path,
            "restored": self.restored,
            "generation": self.generation,
        }


# --------------------------------------------------------------------------
# Scheduler side
# --------------------------------------------------------------------------


def drop_kv(socket_path: str, force: bool = False, timeout: float = 10.0) -> dict:
    """Ask the daemon at `socket_path` to forget its retained KV cache.

    Returns the reply: `{"status": "ok", "dropped": bool}`, or
    `{"status": "busy"}` while an engine holds the lease (unless `force`).
    """
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(socket_path)
        send_msg(sock, {"cmd": "kv_drop", "force": force})
        return recv_msg(sock)


def directory_key(block_pool: BlockPool) -> str:
    from vllm.v1.core import kv_cache_utils

    return _digest(
        (
            bytes(kv_cache_utils.NONE_HASH),
            block_pool.num_gpu_blocks,
            block_pool.hash_block_size,
        )
    )


class KVRestoreBlockPool(BlockPool):
    """Publishes the prefix cache to the weight cache daemon.

    Blocks cached while step N is scheduled are committed when step N's
    output is processed, i.e. after the GPU has written them. Evictions are
    sent synchronously, before the block can be rewritten.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._session: socket.socket | None = None
        self._unsealed: list[tuple[int, Any, int | None]] = []
        self._in_flight: dict[int, list[tuple[int, Any, int | None]]] = {}

    def start_kv_restore(
        self, socket_path: str, generations: list[str | None], restored: bool
    ) -> int:
        """Open the directory session; import it if every worker re-attached
        its previous KV pool. Returns the number of imported blocks."""
        if not self.enable_caching or None in generations:
            return 0
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(60)
        sock.connect(socket_path)
        send_msg(
            sock,
            {
                "cmd": "kv_directory",
                "key": directory_key(self),
                "generations": list(generations),
            },
        )
        reply = recv_msg(sock)
        if reply["status"] != "ok":
            sock.close()
            logger.warning("KV restore: directory held by another engine")
            return 0
        sock.settimeout(None)
        self._session = sock
        entries = reply["entries"] if restored else []
        if not entries:
            return 0
        entries.sort()
        imported = self.import_cached_blocks(
            [h for _, h, _ in entries],
            [b for b, _, _ in entries],
            [n for _, _, n in entries],
        )
        stale = sorted({b for b, _, _ in entries} - set(imported))
        if stale:
            self._send({"op": "evict", "block_ids": stale})
        logger.info("KV restore: imported %d cached blocks", len(imported))
        return len(imported)

    def _send(self, msg: dict) -> None:
        if self._session is None:
            return
        try:
            send_msg(self._session, msg)
        except OSError as e:
            logger.warning("KV restore: lost the directory session (%s)", e)
            self._session = None

    def on_blocks_cached(self, blocks, kv_cache_group_id: int) -> None:
        if self._session is None:
            return
        for block in blocks:
            if block.block_hash is not None:
                self._unsealed.append(
                    (block.block_id, block.block_hash, block.block_hash_num_tokens)
                )

    def on_step_scheduled(self, scheduler_output: "SchedulerOutput") -> None:
        if self._session is None:
            return
        self._in_flight[id(scheduler_output)] = self._unsealed
        self._unsealed = []

    def on_step_output_processed(self, scheduler_output: "SchedulerOutput") -> None:
        batch = self._in_flight.pop(id(scheduler_output), None)
        if not batch:
            return
        # Only blocks still cached under the same hash: a block evicted (and
        # possibly re-cached) since then is not this step's content.
        committed = [
            (block_id, bytes(block_hash), num_tokens)
            for block_id, block_hash, num_tokens in batch
            if self.blocks[block_id].block_hash == block_hash
        ]
        if committed:
            self._send({"op": "commit", "blocks": committed})

    def on_cached_block_evicted(self, block, block_hashes) -> None:
        if self._session is None:
            return
        block_id = block.block_id
        for pending in (self._unsealed, *self._in_flight.values()):
            pending[:] = [e for e in pending if e[0] != block_id]
        self._send({"op": "evict", "block_ids": [block_id]})

    def reset_prefix_cache(self) -> bool:
        reset = super().reset_prefix_cache()
        if reset:
            self._unsealed.clear()
            self._in_flight.clear()
            self._send({"op": "clear"})
        return reset
