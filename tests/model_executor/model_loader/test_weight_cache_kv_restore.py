# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV restore through the weight cache daemon: daemon state, the session
protocol and the scheduler's directory publishing (CPU only)."""

import os
import socket
import tempfile
import threading

import pytest

from vllm.model_executor.model_loader.weight_cache.ipc_backends.serial_utils import (
    SharedFileDescriptor,
    recv_msg,
    send_msg,
)
from vllm.model_executor.model_loader.weight_cache.kv_restore import (
    KVRestoreBlockPool,
    KVRestoreStore,
    handle_kv_request,
    kv_layout_key,
    serve_kv_session,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash


@pytest.fixture(autouse=True)
def _none_hash():
    init_none_hash(sha256)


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


def _close_session(pool):
    pool._session.close()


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


def test_layout_key_covers_the_weights(dist_init):
    """A restart whose weights differ (e.g. another revision) falls back to
    disk loading and must not adopt KV written with the old weights."""
    from tests.v1.core.test_prefix_caching import make_kv_cache_config
    from vllm.config import ModelConfig, VllmConfig

    config = VllmConfig(model_config=ModelConfig("Qwen/Qwen3-0.6B"))
    config.cache_config.kv_cache_layout = "LBHNC"
    kv_cache_config = make_kv_cache_config(16, 8)
    key = kv_layout_key(kv_cache_config, 1 << 20, config)
    assert kv_layout_key(kv_cache_config, 1 << 20, config) == key
    config.model_config.revision = "another-revision"
    assert kv_layout_key(kv_cache_config, 1 << 20, config) != key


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


class _Out:
    """Stands in for a SchedulerOutput (only its identity is used)."""


def _pool_with_session():
    pool = KVRestoreBlockPool(8, enable_caching=True, hash_block_size=4)
    engine_end, daemon_end = socket.socketpair()
    pool._session = engine_end
    daemon_end.settimeout(5)
    return pool, daemon_end


def _cache(pool, block_id, block_hash):
    block = pool.blocks[block_id]
    pool._insert_block_hash(block_hash, block, num_tokens=4 * block_id)
    pool.on_blocks_cached([block], 0)


def test_blocks_commit_after_their_step_output_and_evictions_go_first():
    pool, daemon = _pool_with_session()
    step1, step2 = _Out(), _Out()

    _cache(pool, 1, b"h1")
    _cache(pool, 2, b"h2")
    pool.on_step_scheduled(step1)
    # Async scheduling: step 2 is scheduled before step 1's output arrives.
    _cache(pool, 3, b"h3")
    pool.on_step_scheduled(step2)

    # Block 2 is evicted for reuse: retracted at once, never committed.
    pool._maybe_evict_cached_block(pool.blocks[2])
    assert recv_msg(daemon) == {"op": "evict", "block_ids": [2]}

    pool.on_step_output_processed(step1)
    assert recv_msg(daemon) == {"op": "commit", "blocks": [(1, b"h1", 4)]}
    pool.on_step_output_processed(step2)
    assert recv_msg(daemon) == {"op": "commit", "blocks": [(3, b"h3", 12)]}


def test_reset_prefix_cache_clears_the_directory():
    pool, daemon = _pool_with_session()
    _cache(pool, 1, b"h1")
    pool.on_step_scheduled(_Out())
    assert pool.reset_prefix_cache()
    assert recv_msg(daemon) == {"op": "clear"}


def test_restart_imports_the_directory(tmp_path):
    store = KVRestoreStore()
    path = str(tmp_path / "d.sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    server.listen()

    def serve():
        while True:
            conn, _ = server.accept()
            serve_kv_session(store, conn, recv_msg(conn))

    threading.Thread(target=serve, daemon=True).start()

    # Engine A publishes two committed blocks, then dies.
    a = KVRestoreBlockPool(8, enable_caching=True, hash_block_size=4)
    assert a.start_kv_restore(path, ["g0"], restored=False) == 0
    _cache(a, 1, b"h1")
    _cache(a, 5, b"h5")
    out = _Out()
    a.on_step_scheduled(out)
    a.on_step_output_processed(out)
    _close_session(a)
    for _ in range(3000):  # 30 s: generous under a loaded CI host
        if _directory(store).holder is None:
            break
        threading.Event().wait(0.01)

    # Engine B re-attached the same pools: it gets the prefix cache back.
    b = KVRestoreBlockPool(8, enable_caching=True, hash_block_size=4)
    assert b.start_kv_restore(path, ["g0"], restored=True) == 2
    assert _block_id(b, b"h1") == 1
    assert _block_id(b, b"h5") == 5
    assert b.blocks[5].block_hash_num_tokens == 20
    _close_session(b)


class _DaemonSocket:
    """The daemon's accept loop around a store: a real Unix socket answering
    through the daemon's own request handler."""

    def __init__(self, store, directory, name="vllm_weight_cache_0.sock"):
        self.path = os.path.join(directory, name)
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server.bind(self.path)
        self._server.listen()

        def serve():
            while True:
                try:
                    conn, _ = self._server.accept()
                except OSError:
                    return
                with conn:
                    handle_kv_request(store, conn, recv_msg(conn))

        threading.Thread(target=serve, daemon=True).start()

    def close(self):
        self._server.close()


@pytest.fixture
def socket_dir():
    # AF_UNIX paths are short; pytest's tmp_path can exceed the limit.
    with tempfile.TemporaryDirectory(prefix="kvd") as directory:
        yield directory


def _deposit(store, key="k"):
    """A pool deposited and released by a dead engine; returns the daemon's fd."""
    a = _attach(store, key)
    recv_msg(a)
    read_end, write_end = os.pipe()
    fds = [SharedFileDescriptor(read_end)]
    send_msg(a, {"cmd": "kv_deposit", "size": 4096, "fds": fds})
    recv_msg(a)
    os.close(write_end)
    return a, _pool(store).fds[0]


def test_kv_drop_frees_a_retained_pool(socket_dir):
    from vllm.model_executor.model_loader.weight_cache.kv_restore import drop_kv

    store = KVRestoreStore()
    daemon = _DaemonSocket(store, socket_dir)
    assert drop_kv(daemon.path) == {"status": "ok", "dropped": False}

    a, fd = _deposit(store)
    a.close()
    _wait_released(store)
    assert drop_kv(daemon.path) == {"status": "ok", "dropped": True}
    assert store.pool is None
    with pytest.raises(OSError):
        os.fstat(fd)  # the daemon closed its reference to the memory
    # The next engine starts from an empty pool.
    b = _attach(store)
    assert recv_msg(b)["status"] == "fresh"
    b.close()
    daemon.close()


def test_kv_drop_is_refused_while_an_engine_holds_the_pool(socket_dir):
    from vllm.model_executor.model_loader.weight_cache.kv_restore import drop_kv

    store = KVRestoreStore()
    daemon = _DaemonSocket(store, socket_dir)
    a, fd = _deposit(store)
    assert drop_kv(daemon.path) == {"status": "busy", "dropped": False}
    assert store.pool is not None
    os.fstat(fd)

    # --force drops it anyway; the engine keeps only its own mapping.
    assert drop_kv(daemon.path, force=True) == {"status": "ok", "dropped": True}
    assert store.pool is None
    with pytest.raises(OSError):
        os.fstat(fd)
    a.close()
    daemon.close()


def test_kv_drop_also_forgets_the_prefix_directory(socket_dir):
    from vllm.model_executor.model_loader.weight_cache.kv_restore import drop_kv

    store = KVRestoreStore()
    daemon = _DaemonSocket(store, socket_dir)
    scheduler = _session(
        store, {"cmd": "kv_directory", "key": "k", "generations": ("g",)}
    )
    assert recv_msg(scheduler)["status"] == "ok"
    assert drop_kv(daemon.path)["status"] == "busy"
    scheduler.close()
    for _ in range(3000):  # 30 s: generous under a loaded CI host
        if _directory(store).holder is None:
            break
        threading.Event().wait(0.01)
    assert drop_kv(daemon.path) == {"status": "ok", "dropped": True}
    assert store.directory is None
    daemon.close()


def test_preload_kv_drop_visits_every_daemon_and_reports_busy(socket_dir, capsys):
    from vllm.entrypoints.cli.preload import _kv_drop

    assert _kv_drop(socket_dir, force=False) == 2  # no daemon running

    idle, held = KVRestoreStore(), KVRestoreStore()
    daemons = [
        _DaemonSocket(idle, socket_dir, "vllm_weight_cache_a.sock"),
        _DaemonSocket(held, socket_dir, "vllm_weight_cache_b.sock"),
        # The draft group's daemon is not asked.
        _DaemonSocket(KVRestoreStore(), socket_dir, "vllm_weight_cache_b_draft.sock"),
    ]
    a, _ = _deposit(held)
    assert _kv_drop(socket_dir, force=False) == 1
    out = capsys.readouterr().out
    assert "vllm_weight_cache_a.sock: nothing retained" in out
    assert "vllm_weight_cache_b.sock: busy" in out
    assert "draft" not in out
    assert held.pool is not None

    assert _kv_drop(socket_dir, force=True) == 0
    assert held.pool is None
    a.close()
    for daemon in daemons:
        daemon.close()


@pytest.mark.parametrize("requested", [None, False, True])
@pytest.mark.parametrize("kv_restore", [False, True])
def test_kv_restore_keeps_the_kv_cache_fixed_size(requested, kv_restore):
    """The extensible KV cache (on by default) is grown from memory measured
    after warmup and cannot be one daemon-held allocation, so KV restore turns
    it off, and refuses an explicit request for it."""
    from vllm.config import CacheConfig, LoadConfig, ModelConfig, VllmConfig

    kwargs = dict(
        model_config=ModelConfig("facebook/opt-125m"),
        load_config=LoadConfig(
            load_format="ipc_cache",
            model_loader_extra_config={"kv_restore": kv_restore},
        ),
        cache_config=CacheConfig(enable_extensible_kv_cache=requested),
    )
    if kv_restore and requested:
        with pytest.raises(ValueError, match="KV restore"):
            VllmConfig(**kwargs)
        return
    config = VllmConfig(**kwargs)
    if kv_restore:
        assert config.cache_config.enable_extensible_kv_cache is False
    elif requested is not None:
        assert config.cache_config.enable_extensible_kv_cache is requested
