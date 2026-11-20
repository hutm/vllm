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

The directory session is the writer lease, and the directory is only as good
as the engine's reports: a block's hash must be retracted before its memory is
rewritten, or the next engine would import hashes over other data. So the
engine never rewrites KV the daemon is not told about:

- Reports are queued in memory as blocks are cached and evicted, and sent in
  one batch per scheduler step, before that step is dispatched. The scheduler
  never touches the socket per block, and each send is bounded by a timeout.
- If the session is lost while the daemon is alive (it stopped reading, closed
  the session, or revoked the lease), the engine fails closed: it raises
  `KVRestoreLeaseLost` before dispatching another step, which ends the engine
  with a clear error. If the daemon itself is gone nobody can import the pool,
  and the engine keeps serving without restore.

Only one engine at a time writes a pool (the *writer*); another writer runs
without restore. With `"kv_restore_role": "standby"` an engine instead maps
the writer's pool next to it (no second copy, no writes) and stays idle until
an orchestrator calls the `kv_restore_promote` engine utility. Promotion
revokes the writer at once (it may be frozen rather than dead): the standby
adopts the committed directory, and blocks the revoked writer may still write
(allocated but uncommitted, or touched after revocation) are quarantined
until its session closes plus a grace period.

Fencing a revoked writer. When the daemon revokes a writer it closes the write
side of that writer's directory session, so a live writer sees end-of-file
within one scheduler step and fails closed (see above) before it dispatches
another step. What the revoked writer can still do to the pool, and why the
promoted writer is safe:

- It writes only blocks its scheduler allocated, and every allocation is
  reported (`live`) before the step that uses it is dispatched. The daemon
  therefore knows which blocks the old writer may be writing at the moment of
  revocation; those it had not committed are quarantined by the promoted
  writer from the start. Committed blocks are full and are not rewritten until
  they are evicted, and an eviction is reported before the rewriting step is
  dispatched.
- Steps already dispatched at revocation may still run (up to the async
  scheduling depth). They write only blocks reported `live` before their
  dispatch, or blocks whose eviction or allocation was reported before it.
  Reports that reach the daemon after the revocation are still read: an
  eviction or allocation withdraws the block from the directory and
  quarantines it in the promoted writer (also if it is already adopted);
  commits are ignored.
- After it learns of the revocation (a live writer: within one step; a frozen
  one: when it next runs) it dispatches nothing, so it makes no new
  allocations and no new evictions.
- The quarantine ends once the revoked session has closed plus a grace
  period. Because a fenced writer exits at its next step, the grace only has
  to cover in-flight GPU work of a process that is dead or stopped. It does
  not cover a frozen writer whose in-flight GPU work resumes later than that:
  the orchestrator has to kill the old processes, which is its process-death
  grace.
"""

import collections
import contextlib
import hashlib
import os
import socket
import struct
import threading
import time
import uuid
from collections.abc import Sequence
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
from vllm.v1.core.kv_cache_utils import KVCacheBlock

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

KV_RESTORE_BLOCK_POOL = (
    "vllm.model_executor.model_loader.weight_cache.kv_restore.KVRestoreBlockPool"
)


# Bound on one send to the daemon; a daemon that does not read for this long
# has stopped serving the lease.
DEFAULT_SEND_TIMEOUT_S = 10.0
# The same bound for the daemon's pushes to an engine.
DAEMON_SEND_TIMEOUT_S = 10.0


class KVRestoreLeaseLost(RuntimeError):
    """The engine can no longer tell the daemon what it writes to the KV pool."""


def set_send_timeout(sock: socket.socket, timeout_s: float) -> None:
    """Make sends on a blocking socket fail after `timeout_s` (receives keep
    blocking), so a peer that stops reading cannot hang the sender."""
    seconds = int(timeout_s)
    timeval = struct.pack("ll", seconds, int((timeout_s - seconds) * 1e6))
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, timeval)


KV_RESTORE_ROLES = ("writer", "standby")
# How long a standby waits for the writer's pool at startup.
DEFAULT_STANDBY_WAIT_S = 1800.0


def kv_restore_enabled(vllm_config: "VllmConfig") -> bool:
    load_config = vllm_config.load_config
    extra = load_config.model_loader_extra_config or {}
    return load_config.load_format == "ipc_cache" and bool(extra.get("kv_restore"))


def kv_restore_role(vllm_config: "VllmConfig") -> str:
    extra = vllm_config.load_config.model_loader_extra_config or {}
    role = extra.get("kv_restore_role", "writer")
    if role not in KV_RESTORE_ROLES:
        raise ValueError(
            f"kv_restore_role must be one of {KV_RESTORE_ROLES}, got {role!r}"
        )
    return role


def kv_restore_wait_s(vllm_config: "VllmConfig") -> float:
    extra = vllm_config.load_config.model_loader_extra_config or {}
    return float(extra.get("kv_restore_wait_s", DEFAULT_STANDBY_WAIT_S))


def standby_warmup_shapes(
    token_counts: Sequence[int],
    *,
    block_size: int,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    max_model_len: int,
) -> list[tuple[int, int]]:
    """The `(num_tokens, cached_context)` batches a standby runs before it is
    promoted.

    `token_counts` run as given, with no cached context. The first steps of a
    promoted engine replay the requests the writer had in flight, which finds
    most of each context in the inherited prefix cache. Each request then only
    recomputes what lies past its last full cached block (up to two blocks'
    worth: the block the writer had not committed and a partial one), batched
    with up to `max_num_seqs` others, so the batch sizes depend on the block
    size: `token_counts` tuned for one block size miss them at another (a
    larger default block size moved them out of reach). These batches run with
    one block and several blocks of cached context too.
    """
    bound = min(max_num_seqs * 2 * block_size, max_num_batched_tokens)
    totals: set[int] = set(range(1, min(bound, 32) + 1))
    value = 32.0
    while value < bound:
        totals.add(int(value))
        value *= 1.125
    for blocks in range(1, 2 * max_num_seqs + 1):
        totals.update((blocks * block_size - 1, blocks * block_size))
        totals.add(blocks * block_size + 1)
    shapes = {(min(max(1, n), max_num_batched_tokens), 0) for n in token_counts}
    for total in totals:
        if not 1 <= total <= bound:
            continue
        shapes.add((total, 0))
        for blocks in (1, 4):
            context = min(blocks * block_size, max_model_len - total)
            if context > 0:
                shapes.add((total, context))
    return sorted(shapes)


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
    standbys: set = field(default_factory=set)


@dataclass
class _Directory:
    key: str
    generations: tuple[str, ...]
    # block_id -> (block hash, num tokens covered)
    entries: dict[int, tuple[bytes, int | None]] = field(default_factory=dict)
    # Blocks the writer has allocated and not freed: they may still be written.
    live: set[int] = field(default_factory=set)
    holder: object | None = None
    # Sends a message to the holder's engine (on its directory session).
    push: Any = None
    # A writer revoked by promotion whose session is still open: it may still
    # be running, so what it touches is quarantined, not trusted.
    fenced: object | None = None
    # Tells the holder's engine that it is revoked (closes its session's write
    # side); never blocks.
    fence: Any = None
    # Blocks of a revoked writer the holder must keep out of reuse.
    quarantine: set[int] = field(default_factory=set)


class KVRestoreStore:
    """The daemon's KV state: at most one pool (this GPU's KV memory, held as
    fds) and one prefix directory (kept by the daemon of worker 0)."""

    def __init__(self) -> None:
        self._lock = threading.Condition()
        self.pool: _Pool | None = None
        self.directory: _Directory | None = None

    # -- requests ---------------------------------------------------------

    def probe(self, wait_s: float = 0.0) -> dict | None:
        """The held pool, waiting up to `wait_s` for one to be deposited."""
        with self._lock:
            self._lock.wait_for(lambda: self.pool is not None, timeout=wait_s)
            pool = self.pool
            if pool is None:
                return None
            return {
                "num_blocks": pool.num_blocks,
                "nbytes": pool.nbytes,
                "size": pool.size,
                "busy": pool.holder is not None,
            }

    def attach(
        self, holder: object, key: str, role: str = "writer", wait_s: float = 0.0
    ) -> tuple[str, _Pool | None]:
        """For a writer: `("restore", pool)`, `("fresh", None)` or
        `("busy", None)`. For a standby: `("standby", pool)` once a pool
        with this key is held (waiting up to `wait_s` for its deposit),
        `("mismatch", None)` or `("timeout", None)`."""
        with self._lock:
            if role == "standby":
                self._lock.wait_for(lambda: self.pool is not None, timeout=wait_s)
                pool = self.pool
                if pool is None:
                    return "timeout", None
                if pool.key != key:
                    return "mismatch", None
                pool.standbys.add(holder)
                return "standby", pool
            pool = self.pool
            if pool is not None and pool.holder is not None:
                return "busy", None
            if pool is not None and pool.key == key:
                pool.holder = holder
                return "restore", pool
            self._drop_pool_locked()
            return "fresh", None

    def promote(self, holder: object) -> _Pool | None:
        """Make a standby the pool's writer now. A previous writer still
        connected is revoked, not waited for: the orchestrator has decided it
        is gone (it may be frozen, e.g. stuck in a collective with a dead
        rank), and the directory quarantines whatever it may still touch."""
        with self._lock:
            pool = self.pool
            if pool is None or holder not in pool.standbys:
                return None
            pool.standbys.discard(holder)
            pool.holder = holder
            return pool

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
            self._lock.notify_all()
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
            if self.pool is not None:
                if self.pool.holder is holder:
                    self.pool.holder = None
                self.pool.standbys.discard(holder)
            d = self.directory
            if d is not None and d.holder is holder:
                d.holder = None
                d.push = None
                d.fence = None
            if d is not None and d.fenced is holder:
                # The revoked writer is gone: its quarantine can end after
                # the holder's grace period.
                d.fenced = None
                self._push_locked({"op": "fenced_closed"})
            self._lock.notify_all()

    def open_directory(
        self,
        holder: object,
        key: str,
        generations: tuple[str, ...],
        revoke: bool = False,
        push: Any = None,
        fence: Any = None,
    ) -> dict | None:
        """Hand the directory to a new holder, or None if another scheduler
        holds it and `revoke` is False.

        With `revoke` (a promoted standby) a holder still connected is
        revoked and fenced. Returns `entries` (committed blocks to adopt),
        `quarantine` (blocks the previous writer had allocated but not
        committed, plus any still quarantined: it may still write them) and
        `fenced_open` (whether a revoked writer is still connected; its
        quarantine then lasts until it disconnects)."""
        with self._lock:
            d = self.directory
            if d is not None and d.holder is not None and not revoke:
                return None
            if d is None or d.key != key or d.generations != generations:
                if d is not None and d.holder is not None:
                    return None  # another pool's writer: nothing to take over
                d = self.directory = _Directory(key, generations)
            if d.holder is not None:
                d.fenced = d.holder
                if d.fence is not None:
                    d.fence()
            d.quarantine |= d.live - d.entries.keys()
            d.live = set()
            d.holder = holder
            d.push = push
            d.fence = fence
            return {
                "entries": [(bid, h, n) for bid, (h, n) in d.entries.items()],
                "quarantine": sorted(d.quarantine),
                "fenced_open": d.fenced is not None,
            }

    def apply(self, holder: object, msg: dict) -> None:
        with self._lock:
            d = self.directory
            if d is None:
                return
            op = msg.get("op")
            if holder is d.fenced:
                self._apply_fenced_locked(d, op, msg)
                return
            if holder is not d.holder:
                return
            if op == "commit":
                for block_id, block_hash, num_tokens in msg["blocks"]:
                    d.entries[block_id] = (block_hash, num_tokens)
            elif op == "evict":
                for block_id in msg["block_ids"]:
                    d.entries.pop(block_id, None)
            elif op == "live":
                freed = set(msg["free"])
                d.live -= freed
                d.quarantine -= freed  # released by the holder
                d.live.update(msg["alloc"])
            elif op == "clear":
                d.entries.clear()

    def _apply_fenced_locked(self, d: _Directory, op: str | None, msg: dict) -> None:
        """A revoked writer's late messages: an evict means it may rewrite
        the block and an allocation that it may write it, so both quarantine
        the block (and withdraw it from the directory); commits are not
        trusted."""
        if op == "evict":
            blocks = set(msg["block_ids"])
        elif op == "live":
            blocks = set(msg["alloc"])
        else:
            return
        for block_id in blocks:
            d.entries.pop(block_id, None)
        new = blocks - d.quarantine
        if new:
            d.quarantine |= new
            self._push_locked({"op": "quarantine", "block_ids": sorted(new)})

    def _push_locked(self, msg: dict) -> None:
        d = self.directory
        if d is not None and d.push is not None:
            try:
                d.push(msg)
            except OSError:
                d.push = None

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
    if cmd in ("kv_attach", "kv_directory", "kv_probe"):
        # A persistent session (the open connection is the lease) or a probe
        # that may wait for the writer's pool runs on its own thread with its
        # own copy of the socket.
        threading.Thread(
            target=serve_kv_session,
            args=(store, conn.dup(), request),
            name=f"vllm-kv-session-{cmd}",
            daemon=True,
        ).start()
    elif cmd == "kv_drop":
        status, dropped = store.drop(bool(request.get("force")))
        send_msg(conn, {"status": status, "dropped": dropped})
    else:
        return False
    return True


def serve_kv_session(store: KVRestoreStore, conn: socket.socket, first: dict) -> None:
    """Run one KV request on its own thread: `kv_probe` (may wait for a
    pool), or a persistent `kv_attach` / `kv_directory` session whose open
    connection is the lease."""
    holder = object()
    try:
        if first["cmd"] == "kv_probe":
            probed = store.probe(float(first.get("wait_s", 0.0)))
            send_msg(conn, {"status": "ok", "pool": probed})
        elif first["cmd"] == "kv_attach" and first.get("role") == "standby":
            _serve_standby(store, conn, first, holder)
        elif first["cmd"] == "kv_attach":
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
            send_lock = threading.Lock()
            # A client that stops reading must not stall the daemon's store.
            set_send_timeout(conn, DAEMON_SEND_TIMEOUT_S)

            def push(msg: dict) -> None:
                with send_lock:
                    send_msg(conn, msg)

            def fence() -> None:
                with contextlib.suppress(OSError):
                    conn.shutdown(socket.SHUT_WR)

            # Holding send_lock: no push can overtake the reply.
            with send_lock:
                opened = store.open_directory(
                    holder,
                    first["key"],
                    tuple(first["generations"]),
                    revoke=bool(first.get("revoke")),
                    push=push,
                    fence=fence,
                )
                if opened is None:
                    send_msg(conn, {"status": "busy"})
                    return
                send_msg(conn, {"status": "ok", **opened})
            while True:
                store.apply(holder, recv_msg(conn))
    except (ConnectionError, EOFError, OSError):
        pass
    finally:
        store.release(holder)
        conn.close()


def _serve_standby(
    store: KVRestoreStore, conn: socket.socket, first: dict, holder: object
) -> None:
    status, pool = store.attach(
        holder, first["key"], "standby", float(first.get("wait_s", 0.0))
    )
    if pool is None:
        send_msg(conn, {"status": status})
        return
    send_msg(
        conn,
        {
            "status": "standby",
            "generation": pool.generation,
            "size": pool.size,
            "fds": [SharedFileDescriptor(os.dup(fd)) for fd in pool.fds],
        },
    )
    while True:
        msg = recv_msg(conn)
        if msg.get("cmd") != "kv_promote":
            continue
        if store.promote(holder) is None:
            send_msg(conn, {"status": "gone"})
            continue
        send_msg(conn, {"status": "ok"})
        # Now the writer: hold the lease until the engine goes away.
        while conn.recv(4096):
            pass
        return


# --------------------------------------------------------------------------
# Worker side
# --------------------------------------------------------------------------


class KVRestoreClient:
    """A worker's KV session with its GPU's daemon."""

    def __init__(
        self,
        socket_path: str,
        timeout: float = 60.0,
        role: str = "writer",
        standby_wait_s: float = DEFAULT_STANDBY_WAIT_S,
    ):
        self.socket_path = socket_path
        self.timeout = timeout
        self.role = role
        self.standby_wait_s = standby_wait_s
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
        """The pool this GPU's daemon holds. A standby waits for the writer
        to deposit one."""
        wait_s = self.standby_wait_s if self.role == "standby" else 0.0
        try:
            with self._connect() as sock:
                sock.settimeout(self.timeout + wait_s)
                send_msg(sock, {"cmd": "kv_probe", "wait_s": wait_s})
                return recv_msg(sock).get("pool")
        except OSError as e:
            logger.warning("KV restore: cannot reach the daemon (%s)", e)
            return None

    def attach(
        self, key: str, nbytes: int, num_blocks: int, device: torch.device
    ) -> torch.Tensor | None:
        """Return the KV backing buffer (restored or fresh), or None to let the
        engine allocate it normally (daemon busy or unreachable)."""
        device_index = device.index if device.index is not None else 0
        if self.role == "standby":
            return self._attach_standby(key, nbytes, num_blocks, device_index)
        try:
            sock = self._connect()
        except OSError as e:
            logger.warning("KV restore: cannot reach the daemon (%s)", e)
            return None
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

    def _attach_standby(
        self, key: str, nbytes: int, num_blocks: int, device_index: int
    ) -> torch.Tensor:
        """Map the writer's pool (waiting for its deposit) without writing it."""
        sock = self._connect()
        sock.settimeout(self.timeout + self.standby_wait_s)
        send_msg(
            sock,
            {
                "cmd": "kv_attach",
                "role": "standby",
                "key": key,
                "nbytes": nbytes,
                "num_blocks": num_blocks,
                "wait_s": self.standby_wait_s,
            },
        )
        reply = recv_msg(sock)
        if reply["status"] != "standby":
            sock.close()
            raise RuntimeError(
                f"KV restore standby: no matching KV pool from the writer "
                f"({reply['status']}); the standby needs the writer's KV layout"
            )
        fds = reply["fds"]
        try:
            allocation = VmmAllocation(reply["size"], device_index, fds[0])
        finally:
            for fd in fds:
                fd.close()
        sock.settimeout(None)
        self.session = sock
        self.allocation = allocation
        self.restored = True
        self.generation = reply["generation"]
        logger.info(
            "KV restore: standby mapped the writer's KV cache (%.2f GiB)",
            nbytes / (1 << 30),
        )
        return allocation.tensor()[:nbytes].view(torch.int8)

    def promote(self, timeout_s: float) -> None:
        """Become the pool's writer now, revoking a previous writer that is
        still connected (`timeout_s` bounds the daemon round trip)."""
        if self.role != "standby":
            return
        assert self.session is not None
        self.session.settimeout(timeout_s)
        send_msg(self.session, {"cmd": "kv_promote"})
        reply = recv_msg(self.session)
        self.session.settimeout(None)
        if reply["status"] != "ok":
            raise RuntimeError(
                f"KV restore: the daemon no longer holds this standby's KV pool "
                f"({reply['status']})"
            )
        self.role = "writer"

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
    sent before the step that may rewrite the block is dispatched. Reports are
    batched per step; see the module docstring for the failure rule.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._session: socket.socket | None = None
        self._socket_path: str | None = None
        self.send_timeout_s = DEFAULT_SEND_TIMEOUT_S
        self._unsealed: list[tuple[int, Any, int | None]] = []
        self._in_flight: dict[int, list[tuple[int, Any, int | None]]] = {}
        # Reports not yet sent to the daemon, in order.
        self._outbox: list[dict] = []
        self._lost: KVRestoreLeaseLost | None = None
        # block_id -> allocated (True) or freed (False) since the last report.
        self._live_changes: dict[int, bool] = {}
        # Blocks a revoked or dead writer may still write: held out of reuse.
        self._quarantine: dict[int, KVCacheBlock] = {}
        # Quarantined blocks still referenced by running requests here.
        self._pending_quarantine: set[int] = set()
        self._quarantine_grace_s = 2.0
        self._quarantine_deadline: float | None = None
        # What the daemon pushed, read by a thread so the scheduler never waits
        # on the socket; `_link_error` is set when the session ends.
        self._inbox: collections.deque[dict] = collections.deque()
        self._link_error: str | None = None

    def start_kv_restore(
        self,
        socket_path: str,
        generations: list[str | None],
        restored: bool,
        timeout_s: float = 60.0,
        quarantine_grace_s: float = 2.0,
        revoke: bool = False,
    ) -> int:
        """Open the directory session; with `revoke` (a promoted standby)
        take it over from a writer that may still be connected. If every
        worker re-attached its previous KV pool, import the committed
        directory and quarantine the blocks the previous writer may still
        write. Returns the number of imported blocks."""
        if not self.enable_caching or None in generations:
            return 0
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout_s)
        sock.connect(socket_path)
        self._socket_path = socket_path
        send_msg(
            sock,
            {
                "cmd": "kv_directory",
                "key": directory_key(self),
                "generations": list(generations),
                "revoke": revoke,
            },
        )
        reply = recv_msg(sock)
        if reply["status"] != "ok":
            sock.close()
            logger.warning("KV restore: directory held by another engine")
            return 0
        sock.settimeout(None)
        set_send_timeout(sock, self.send_timeout_s)
        self._session = sock
        threading.Thread(
            target=self._receive, args=(sock,), name="kv-restore-session", daemon=True
        ).start()
        if not restored:
            return 0
        self._quarantine_grace_s = quarantine_grace_s
        self._quarantine_ids(reply["quarantine"])
        if self._quarantine and not reply["fenced_open"]:
            self._quarantine_deadline = time.monotonic() + quarantine_grace_s
        entries = reply["entries"]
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
            self._flush()
        logger.info(
            "KV restore: imported %d cached blocks, quarantined %d of the "
            "previous writer",
            len(imported),
            len(self._quarantine) + len(self._pending_quarantine),
        )
        return len(imported)

    # -- quarantine -------------------------------------------------------

    def _quarantine_ids(self, block_ids: list[int]) -> None:
        """Hold blocks a revoked or dead writer may still write out of reuse
        and out of the prefix cache."""
        for block_id in block_ids:
            block = self.blocks[block_id]
            if block.is_null or block_id in self._quarantine:
                continue
            if block.ref_cnt != 0:
                # A running request already uses it (adopted, then evicted by
                # the old writer): unavoidable race; keep it out of reuse.
                self._pending_quarantine.add(block_id)
                logger.warning(
                    "KV restore: block %d is in use but the previous writer "
                    "may rewrite it; quarantining it once freed",
                    block_id,
                )
                continue
            self._hold(block)

    def _hold(self, block: KVCacheBlock) -> None:
        self._maybe_evict_cached_block(block)
        self.free_block_queue.remove(block)
        block.ref_cnt = 1
        self._quarantine[block.block_id] = block
        self._live_changes.pop(block.block_id, None)

    def release_quarantine(self) -> int:
        """Return quarantined blocks to the free pool. Returns their number."""
        blocks = list(self._quarantine.values())
        self._quarantine.clear()
        self._pending_quarantine.clear()
        self._quarantine_deadline = None
        if not blocks:
            return 0
        for block in blocks:
            block.ref_cnt = 0
        self.free_block_queue.append_n(blocks)
        self._send({"op": "live", "alloc": [], "free": [b.block_id for b in blocks]})
        logger.info("KV restore: released %d quarantined blocks", len(blocks))
        return len(blocks)

    def _receive(self, sock: socket.socket) -> None:
        """Read the daemon's pushes until the session ends."""
        try:
            while True:
                self._inbox.append(recv_msg(sock))
        except (OSError, EOFError) as e:
            if self._session is sock:  # not closed by this engine
                self._link_error = (
                    "the daemon closed the session (this writer was revoked by a "
                    f"promoted standby, or the daemon dropped it): {e!r}"
                )

    def _poll_daemon(self) -> None:
        """Apply what the daemon pushed: blocks a revoked writer touched
        after promotion, and its disconnect (which starts the grace). A session
        that ended is a lost lease."""
        self._check_lease()
        while self._inbox:
            msg = self._inbox.popleft()
            if msg.get("op") == "quarantine":
                self._quarantine_ids(msg["block_ids"])
            elif msg.get("op") == "fenced_closed":
                self._quarantine_deadline = time.monotonic() + self._quarantine_grace_s
        if self._link_error is not None and self._session is not None:
            self._lease_lost(self._link_error)

    def _maybe_release_quarantine(self) -> None:
        self._poll_daemon()
        if (
            self._quarantine_deadline is not None
            and time.monotonic() >= self._quarantine_deadline
        ):
            self.release_quarantine()

    def get_num_free_blocks(self) -> int:
        self._maybe_release_quarantine()
        return super().get_num_free_blocks()

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        self._maybe_release_quarantine()
        return super().get_new_blocks(num_blocks)

    # -- live blocks ------------------------------------------------------

    def on_blocks_allocated(self, blocks: list[KVCacheBlock]) -> None:
        if self._session is None:
            return
        for block in blocks:
            if not block.is_null:
                self._live_changes[block.block_id] = True

    def on_blocks_released(self, blocks: list[KVCacheBlock]) -> None:
        if self._session is None:
            return
        for block in blocks:
            if block.is_null:
                continue
            if block.block_id in self._pending_quarantine:
                self._pending_quarantine.discard(block.block_id)
                self._hold(block)
            else:
                self._live_changes[block.block_id] = False

    # -- daemon reports ---------------------------------------------------

    def _send(self, msg: dict) -> None:
        """Queue a report; `_flush` sends it."""
        if self._session is not None:
            self._outbox.append(msg)

    def _flush(self) -> None:
        """Send the queued reports, merging neighbours of the same kind, with
        a bounded wait. A failure is a lost lease (see `_lease_lost`)."""
        self._check_lease()
        if not self._outbox:
            return
        outbox, self._outbox = self._outbox, []
        batch: list[dict] = []
        for msg in outbox:
            merge = {"evict": "block_ids", "commit": "blocks"}.get(msg["op"])
            if batch and merge and batch[-1]["op"] == msg["op"]:
                batch[-1] = {**batch[-1], merge: batch[-1][merge] + msg[merge]}
            else:
                batch.append(msg)
        try:
            assert self._session is not None
            for msg in batch:
                send_msg(self._session, msg)
        except OSError as e:
            self._lease_lost(f"sending to the daemon failed: {e!r}")

    def close_kv_restore(self) -> None:
        """Give up the directory session (and with it the writer lease)."""
        session, self._session = self._session, None
        self._outbox.clear()
        if session is None:
            return
        # shutdown wakes the thread reading the session and tells the daemon.
        with contextlib.suppress(OSError):
            session.shutdown(socket.SHUT_RDWR)
        session.close()

    def _check_lease(self) -> None:
        if self._lost is not None:
            raise self._lost

    def _lease_lost(self, reason: str) -> None:
        """The session is gone. If the daemon is alive, stop (raise): it holds
        a directory this engine can no longer keep true. If the daemon is gone
        nobody can import the pool, so keep serving without restore."""
        self.close_kv_restore()
        if not self._daemon_reachable():
            logger.warning(
                "KV restore: the daemon is gone (%s); serving without restore", reason
            )
            return
        self._lost = KVRestoreLeaseLost(
            f"KV restore: lost the writer lease ({reason}) while the weight cache "
            "daemon is still running. This engine can no longer report which "
            "blocks it rewrites, so it stops instead of letting the next engine "
            "import hashes over rewritten KV."
        )
        logger.error("%s", self._lost)
        raise self._lost

    def _daemon_reachable(self) -> bool:
        if self._socket_path is None:
            return False
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        probe.settimeout(1.0)
        try:
            probe.connect(self._socket_path)
            return True
        except OSError:
            return False
        finally:
            probe.close()

    def on_blocks_cached(self, blocks, kv_cache_group_id: int) -> None:
        if self._session is None:
            return
        for block in blocks:
            if block.block_hash is not None:
                self._unsealed.append(
                    (block.block_id, block.block_hash, block.block_hash_num_tokens)
                )

    def on_step_scheduled(self, scheduler_output: "SchedulerOutput") -> None:
        self._check_lease()
        self._poll_daemon()
        if self._session is None:
            return
        if self._live_changes:
            # Before the step runs: a dead writer's in-flight blocks must be
            # known to whoever takes the pool over.
            changes, self._live_changes = self._live_changes, {}
            self._send(
                {
                    "op": "live",
                    "alloc": [b for b, live in changes.items() if live],
                    "free": [b for b, live in changes.items() if not live],
                }
            )
        self._in_flight[id(scheduler_output)] = self._unsealed
        self._unsealed = []
        # The evictions this step's allocations caused reach the daemon before
        # the step is dispatched and can rewrite the blocks.
        self._flush()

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
            self._flush()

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
            self._flush()
        return reset
