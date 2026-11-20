# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV restore through the weight cache daemon: daemon state, the session
protocol and the scheduler's directory publishing (CPU only)."""

import os
import socket
import threading

from vllm.model_executor.model_loader.weight_cache.ipc_backends.serial_utils import (
    SharedFileDescriptor,
    recv_msg,
    send_msg,
)
from vllm.model_executor.model_loader.weight_cache.kv_restore import (
    KVRestoreStore,
    serve_kv_session,
)


def _session(store: KVRestoreStore, first: dict) -> socket.socket:
    """Start a daemon-side session thread; return the engine's end."""
    engine_end, daemon_end = socket.socketpair()
    send_msg(engine_end, first)
    daemon_first = recv_msg(daemon_end)
    threading.Thread(
        target=serve_kv_session, args=(store, daemon_end, daemon_first), daemon=True
    ).start()
    return engine_end


def _attach(store, key="k"):
    return _session(
        store, {"cmd": "kv_attach", "key": key, "nbytes": 4, "num_blocks": 2}
    )


def _directory(store):
    assert store.directory is not None
    return store.directory


def _pool(store):
    assert store.pool is not None
    return store.pool


def _block_id(pool, block_hash):
    block = pool.cached_block_hash_to_block.get_one_block(block_hash)
    assert block is not None
    return block.block_id


def _polled(pool):
    pool._poll_daemon()
    return pool


def _released(pool):
    pool._maybe_release_quarantine()
    return set(pool._quarantine)


def _wait_released(store):
    for _ in range(3000):  # 30 s: generous under a loaded CI host
        if store.pool is None or _pool(store).holder is None:
            return
        threading.Event().wait(0.01)
    raise AssertionError("lease not released")


def test_fresh_deposit_then_restore_hands_back_the_same_memory():
    store = KVRestoreStore()
    read_end, write_end = os.pipe()

    a = _attach(store)
    assert recv_msg(a)["status"] == "fresh"
    fds = [SharedFileDescriptor(read_end)]
    send_msg(a, {"cmd": "kv_deposit", "size": 4096, "fds": fds})
    generation = recv_msg(a)["generation"]

    # A second engine is refused while the first holds the lease.
    busy = _attach(store)
    assert recv_msg(busy)["status"] == "busy"

    a.close()  # engine A dies: the daemon keeps the memory
    _wait_released(store)

    b = _attach(store)
    reply = recv_msg(b)
    (fd,) = reply.pop("fds")
    assert reply == {"status": "restore", "generation": generation, "size": 4096}
    os.write(write_end, b"kv")
    assert os.read(fd.fileno(), 2) == b"kv"  # the very object engine A deposited
    fd.close()
    b.close()
    os.close(write_end)


def test_layout_change_drops_the_held_pool():
    store = KVRestoreStore()
    read_end, write_end = os.pipe()
    a = _attach(store, key="old")
    recv_msg(a)
    fds = [SharedFileDescriptor(read_end)]
    send_msg(a, {"cmd": "kv_deposit", "size": 4096, "fds": fds})
    recv_msg(a)
    a.close()
    _wait_released(store)

    b = _attach(store, key="new")
    assert recv_msg(b)["status"] == "fresh"
    # The daemon closed its copy of the old pool's fd.
    os.close(write_end)
    assert store.pool is None
    b.close()


def test_directory_survives_only_with_matching_generations():
    store = KVRestoreStore()
    holder = object()
    assert store.open_directory(holder, "dk", ("g0",)) == []
    store.apply(holder, {"op": "commit", "blocks": [(1, b"h1", 16), (2, b"h2", 32)]})
    store.apply(holder, {"op": "evict", "block_ids": [2]})
    store.release(holder)

    assert store.open_directory(object(), "dk", ("g0",)) == [(1, b"h1", 16)]
    store.release(_directory(store).holder)
    # A worker re-allocated its KV (new generation): nothing is reusable.
    assert store.open_directory(object(), "dk", ("g1",)) == []
