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

import os
import socket
import threading
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.model_executor.model_loader.weight_cache.ipc_backends.serial_utils import (
    SharedFileDescriptor,
    recv_msg,
    send_msg,
)

if TYPE_CHECKING:
    pass

logger = init_logger(__name__)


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
