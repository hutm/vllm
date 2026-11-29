# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV restore through the weight cache daemon: daemon state, the session
protocol and the scheduler's directory publishing (CPU only)."""

import os
import socket
import tempfile
import threading
import time

import pytest

from vllm.model_executor.model_loader.weight_cache.ipc_backends.serial_utils import (
    SharedFileDescriptor,
    recv_msg,
    send_msg,
)
from vllm.model_executor.model_loader.weight_cache.kv_restore import (
    KVRestoreBlockPool,
    KVRestoreLeaseLost,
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
    opened = store.open_directory(holder, "dk", ("g0",))
    assert opened is not None and opened["entries"] == []
    store.apply(holder, {"op": "commit", "blocks": [(1, b"h1", 16), (2, b"h2", 32)]})
    store.apply(holder, {"op": "evict", "block_ids": [2]})
    store.release(holder)

    assert store.open_directory(object(), "dk", ("g0",)) == {
        "entries": [(1, b"h1", 16)],
        "quarantine": [],
        "fenced_open": False,
    }
    # A second scheduler is refused while the first holds the directory.
    assert store.open_directory(object(), "dk", ("g0",)) is None
    store.release(_directory(store).holder)
    # A worker re-allocated its KV (new generation): nothing is reusable.
    opened = store.open_directory(object(), "dk", ("g1",))
    assert opened is not None and opened["entries"] == []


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

    # Block 2 is evicted for reuse: retracted before the step that may rewrite
    # it is dispatched (nothing is sent per block), never committed.
    pool._maybe_evict_cached_block(pool.blocks[2])
    pool.on_step_scheduled(_Out())
    assert recv_msg(daemon) == {"op": "evict", "block_ids": [2]}

    pool.on_step_output_processed(step1)
    assert recv_msg(daemon) == {"op": "commit", "blocks": [(1, b"h1", 4)]}
    pool.on_step_output_processed(step2)
    assert recv_msg(daemon) == {"op": "commit", "blocks": [(3, b"h3", 12)]}


def test_reports_are_batched_into_one_send_per_step():
    pool, daemon = _pool_with_session()
    for block_id in (1, 2, 3, 4):
        _cache(pool, block_id, b"h%d" % block_id)
    pool.on_step_scheduled(_Out())
    for block_id in (1, 2, 3):
        pool._maybe_evict_cached_block(pool.blocks[block_id])
    # Nothing touched the socket per block.
    daemon.setblocking(False)
    with pytest.raises(BlockingIOError):
        daemon.recv(1)
    daemon.settimeout(5)
    pool.on_step_scheduled(_Out())
    assert recv_msg(daemon) == {"op": "evict", "block_ids": [1, 2, 3]}
    daemon.setblocking(False)
    with pytest.raises(BlockingIOError):
        daemon.recv(1)


def test_reset_prefix_cache_clears_the_directory():
    pool, daemon = _pool_with_session()
    _cache(pool, 1, b"h1")
    pool.on_step_scheduled(_Out())
    assert pool.reset_prefix_cache()
    assert recv_msg(daemon) == {"op": "clear"}


def _directory_server(store: KVRestoreStore, tmp_path) -> str:
    """A daemon socket serving each KV session on its own thread."""
    path = str(tmp_path / "d.sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    server.listen()

    def serve():
        while True:
            conn, _ = server.accept()
            threading.Thread(
                target=serve_kv_session,
                args=(store, conn, recv_msg(conn)),
                daemon=True,
            ).start()

    threading.Thread(target=serve, daemon=True).start()
    return path


def test_restart_imports_the_directory(tmp_path):
    store = KVRestoreStore()
    path = _directory_server(store, tmp_path)

    # Engine A publishes two committed blocks, then dies.
    a = KVRestoreBlockPool(8, enable_caching=True, hash_block_size=4)
    assert a.start_kv_restore(path, ["g0"], restored=False) == 0
    _cache(a, 1, b"h1")
    _cache(a, 5, b"h5")
    out = _Out()
    a.on_step_scheduled(out)
    a.on_step_output_processed(out)
    a.close_kv_restore()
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
    b.close_kv_restore()


class _RecordingStore(KVRestoreStore):
    def __init__(self):
        super().__init__()
        self.ops: list[dict] = []

    def apply(self, holder, msg):
        self.ops.append(msg)
        super().apply(holder, msg)


def test_restart_retracts_directory_entries_it_could_not_import_once(tmp_path):
    store = _RecordingStore()
    path = _directory_server(store, tmp_path)
    a = KVRestoreBlockPool(8, enable_caching=True, hash_block_size=4)
    assert a.start_kv_restore(path, ["g0"], restored=False) == 0
    _cache(a, 1, b"h1")
    _cache(a, 5, b"h5")
    out = _Out()
    a.on_step_scheduled(out)
    a.on_step_output_processed(out)
    a.close_kv_restore()
    for _ in range(3000):  # 30 s: generous under a loaded CI host
        if _directory(store).holder is None:
            break
        threading.Event().wait(0.01)
    store.ops.clear()

    # Engine B already caches h5 in another block, so block 5 cannot be imported.
    b = KVRestoreBlockPool(8, enable_caching=True, hash_block_size=4)
    _cache(b, 2, b"h5")
    assert b.start_kv_restore(path, ["g0"], restored=True) == 1
    for _ in range(500):
        if any(op["op"] == "evict" for op in store.ops):
            break
        threading.Event().wait(0.01)
    b.close_kv_restore()
    assert [op for op in store.ops if op["op"] == "evict"] == [
        {"op": "evict", "block_ids": [5]}
    ]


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


def _retained_pool(store, key="k"):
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

    a, fd = _retained_pool(store)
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
    a, fd = _retained_pool(store)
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
    a, _ = _retained_pool(held)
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


class _FakeDaemon:
    """A daemon that completes the directory handshake and then misbehaves."""

    def __init__(self, tmp_path):
        self.path = str(tmp_path / "fake.sock")
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(self.path)
        self.server.listen()
        self.conn: socket.socket | None = None
        self.opened = threading.Event()
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        conn, _ = self.server.accept()
        recv_msg(conn)
        send_msg(conn, {"status": "ok", "entries": []})
        self.conn = conn
        self.opened.set()

    def pool(self, send_timeout_s: float = 0.3) -> KVRestoreBlockPool:
        pool = KVRestoreBlockPool(8, enable_caching=True, hash_block_size=4)
        pool.send_timeout_s = send_timeout_s
        assert pool.start_kv_restore(self.path, ["g0"], restored=False) == 0
        assert self.opened.wait(5)
        return pool


def test_a_daemon_that_stops_reading_ends_the_engine_within_the_timeout(tmp_path):
    daemon = _FakeDaemon(tmp_path)  # never reads after the handshake
    pool = daemon.pool(send_timeout_s=0.3)
    started = time.monotonic()
    with pytest.raises(KVRestoreLeaseLost, match="lost the writer lease"):
        # Evictions far beyond any socket buffer: the send must give up.
        pool._send({"op": "evict", "block_ids": list(range(2_000_000))})
        pool.on_step_scheduled(_Out())
    assert time.monotonic() - started < 10
    # Lost stays lost: no further step is dispatched.
    with pytest.raises(KVRestoreLeaseLost):
        pool.on_step_scheduled(_Out())


def test_a_dropped_session_ends_the_engine_before_the_next_step(tmp_path):
    daemon = _FakeDaemon(tmp_path)
    pool = daemon.pool()
    _cache(pool, 1, b"h1")
    pool.on_step_scheduled(_Out())  # healthy
    assert daemon.conn is not None
    daemon.conn.close()  # the daemon drops this engine, but keeps running
    pool._maybe_evict_cached_block(pool.blocks[1])
    with pytest.raises(KVRestoreLeaseLost):
        for _ in range(100):  # the first send after the drop may still succeed
            pool._send({"op": "evict", "block_ids": [1]})
            pool.on_step_scheduled(_Out())
            time.sleep(0.01)


def test_a_vanished_daemon_does_not_stop_the_engine(tmp_path):
    daemon = _FakeDaemon(tmp_path)
    pool = daemon.pool()
    assert daemon.conn is not None
    daemon.conn.close()
    daemon.server.close()
    os.unlink(daemon.path)  # nobody can import this pool any more
    for _ in range(100):
        pool._send({"op": "evict", "block_ids": [1]})
        pool.on_step_scheduled(_Out())
        if pool._session is None:
            break
        time.sleep(0.01)
    assert pool._session is None  # restore is off, serving continues
    pool.on_step_scheduled(_Out())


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


# -- standby and promotion ---------------------------------------------------


def _standby(store, key="k", wait_s=5.0):
    return _session(
        store,
        {
            "cmd": "kv_attach",
            "role": "standby",
            "key": key,
            "nbytes": 4,
            "num_blocks": 2,
            "wait_s": wait_s,
        },
    )


def _deposit(store, key="k"):
    read_end, write_end = os.pipe()
    a = _attach(store, key)
    assert recv_msg(a)["status"] == "fresh"
    fds = [SharedFileDescriptor(read_end)]
    send_msg(a, {"cmd": "kv_deposit", "size": 4096, "fds": fds})
    generation = recv_msg(a)["generation"]
    return a, write_end, generation


def test_standby_waits_for_the_writers_pool_and_maps_it_without_the_lease():
    store = KVRestoreStore()
    # The standby usually boots next to the writer and attaches first.
    standby = _standby(store)
    other = _standby(store)
    a, write_end, generation = _deposit(store)
    for s in (standby, other):
        reply = recv_msg(s)
        (fd,) = reply.pop("fds")
        assert reply == {"status": "standby", "generation": generation, "size": 4096}
        os.write(write_end, b"x")
        assert os.read(fd.fileno(), 1) == b"x"  # the writer's memory
        fd.close()
    # Standbys never take the lease: a second writer is still refused.
    assert recv_msg(_attach(store))["status"] == "busy"
    assert _pool(store).holder is not None and len(_pool(store).standbys) == 2


def test_standby_with_another_layout_or_no_writer_is_refused():
    store = KVRestoreStore()
    assert recv_msg(_standby(store, wait_s=0.05))["status"] == "timeout"
    _deposit(store, key="k")
    assert recv_msg(_standby(store, key="other"))["status"] == "mismatch"


def test_promote_revokes_a_writer_that_is_still_connected():
    """The old writer may be frozen (e.g. stuck in a collective with a dead
    rank): promotion takes the lease at once, without waiting for it."""
    store = KVRestoreStore()
    a, _, _ = _deposit(store)
    s = _standby(store)
    assert recv_msg(s)["status"] == "standby"

    send_msg(s, {"cmd": "kv_promote"})
    assert recv_msg(s) == {"status": "ok"}  # writer A is still connected
    holder = _pool(store).holder
    assert holder is not None and not _pool(store).standbys
    a.close()  # the revoked writer's later exit does not drop the new lease
    threading.Event().wait(0.1)
    assert _pool(store).holder is holder


def _wait(cond):
    for _ in range(3000):  # 30 s: generous under a loaded CI host
        if cond():
            return
        threading.Event().wait(0.01)
    raise AssertionError("condition not met")


def test_promotion_fences_the_old_writer_and_quarantines_what_it_touches(tmp_path):
    store = KVRestoreStore()
    path = _directory_server(store, tmp_path)

    # Writer A: blocks 1 and 5 committed; 2 and 3 allocated, not committed.
    a = KVRestoreBlockPool(8, enable_caching=True, hash_block_size=4)
    assert a.start_kv_restore(path, ["g0"], restored=False) == 0
    _cache(a, 1, b"h1")
    _cache(a, 5, b"h5")
    out = _Out()
    a.on_step_scheduled(out)
    a.on_step_output_processed(out)
    a._send({"op": "live", "alloc": [2, 3], "free": []})
    a._flush()
    _wait(lambda: _directory(store).live == {2, 3})

    # Standby B is promoted while A is still connected (frozen).
    b = KVRestoreBlockPool(8, enable_caching=True, hash_block_size=4)
    assert b.start_kv_restore(path, ["g0"], restored=True, revoke=True) == 2
    assert set(b._quarantine) == {2, 3}
    assert b._quarantine_deadline is None  # A's session is still open
    assert _block_id(b, b"h5") == 5

    # A's late reports (sent before it noticed the fence; a live A would stop
    # at its next step): its commit is ignored; its evict of adopted block 5
    # and its allocation of block 4 quarantine them in B.
    late = a._session
    assert late is not None
    send_msg(late, {"op": "commit", "blocks": [(6, b"h6", 28)]})
    send_msg(late, {"op": "evict", "block_ids": [5]})
    send_msg(late, {"op": "live", "alloc": [4], "free": []})
    _wait(lambda: _directory(store).quarantine >= {2, 3, 4, 5})
    _wait(lambda: _released(b) == {2, 3, 4, 5})
    assert 6 not in _directory(store).entries
    assert 5 not in _directory(store).entries
    assert b.cached_block_hash_to_block.get_one_block(b"h5") is None
    free = b.get_num_free_blocks()

    # A exits: the quarantine ends after the grace period.
    a.close_kv_restore()
    b._quarantine_grace_s = 0.05
    _wait(lambda: _polled(b)._quarantine_deadline is not None)
    threading.Event().wait(0.1)
    assert b.get_num_free_blocks() == free + 4
    assert not b._quarantine
    b._flush()  # the release is reported with the next step's reports
    _wait(lambda: not _directory(store).quarantine)
    b.close_kv_restore()


def test_a_block_in_use_is_quarantined_once_freed(tmp_path):
    pool, daemon_end = _pool_with_session()
    blocks = pool.get_new_blocks(1)
    pool._quarantine_ids([blocks[0].block_id])
    assert blocks[0].block_id in pool._pending_quarantine
    pool.free_blocks(blocks)
    assert blocks[0].block_id in pool._quarantine
    assert pool.get_num_free_blocks() == 6  # 8 blocks - null - quarantined


def test_promotion_quarantines_the_old_writers_uncommitted_blocks():
    store = KVRestoreStore()
    old = object()
    store.open_directory(old, "dk", ("g0",))
    store.apply(old, {"op": "commit", "blocks": [(1, b"h1", 16)]})
    # Blocks 1-4 allocated; 4 freed again; 2 and 3 never committed.
    store.apply(old, {"op": "live", "alloc": [1, 2, 3, 4], "free": []})
    store.apply(old, {"op": "live", "alloc": [], "free": [4]})
    store.release(old)  # the old writer's scheduler died

    opened = store.open_directory(object(), "dk", ("g0",))
    assert opened == {
        "entries": [(1, b"h1", 16)],
        "quarantine": [2, 3],
        "fenced_open": False,
    }


def test_pool_quarantines_blocks_until_the_grace_or_an_explicit_release():
    pool, daemon_end = _pool_with_session()
    free = pool.get_num_free_blocks()
    pool._quarantine_ids([2, 3])
    assert pool.get_num_free_blocks() == free - 2
    got = pool.get_new_blocks(free - 2)
    assert {b.block_id for b in got}.isdisjoint({2, 3})
    pool.free_blocks(got)

    # The orchestrator proved the old writer's GPU work stopped.
    assert pool.release_quarantine() == 2
    pool._flush()
    assert recv_msg(daemon_end) == {"op": "live", "alloc": [], "free": [2, 3]}
    assert pool.get_num_free_blocks() == free

    # Without an explicit release, the grace period ends the quarantine.
    pool._quarantine_ids([4])
    pool._quarantine_deadline = 0.0
    assert pool.get_num_free_blocks() == free
    pool._flush()
    assert recv_msg(daemon_end) == {"op": "live", "alloc": [], "free": [4]}


def test_live_blocks_are_reported_before_the_step_runs():
    pool, daemon_end = _pool_with_session()
    blocks = pool.get_new_blocks(2)
    pool.free_blocks(blocks[1:])
    pool.on_step_scheduled(_Out())
    assert recv_msg(daemon_end) == {
        "op": "live",
        "alloc": [blocks[0].block_id],
        "free": [blocks[1].block_id],
    }


def test_a_revoked_writer_learns_of_it_and_stops_before_its_next_step(tmp_path):
    store = KVRestoreStore()
    path = _directory_server(store, tmp_path)
    old = KVRestoreBlockPool(8, enable_caching=True, hash_block_size=4)
    assert old.start_kv_restore(path, ["g0"], restored=False) == 0
    _cache(old, 1, b"h1")
    out = _Out()
    old.on_step_scheduled(out)
    old.on_step_output_processed(out)

    # The old writer's commit is asynchronous: promote once the daemon has it.
    _wait(lambda: len(_directory(store).entries) == 1)
    new = KVRestoreBlockPool(8, enable_caching=True, hash_block_size=4)
    assert new.start_kv_restore(path, ["g0"], restored=True, revoke=True) == 1

    # The fence reaches the old writer without it sending anything.
    _wait(lambda: old._link_error is not None)
    with pytest.raises(KVRestoreLeaseLost, match="revoked"):
        old.on_step_scheduled(_Out())
    with pytest.raises(KVRestoreLeaseLost):
        old.get_new_blocks(1)  # and nothing else it does goes on
    # The promoted writer is unaffected and keeps the directory.
    new.on_step_scheduled(_Out())
    assert store.directory is not None and _directory(store).holder is not None


def test_a_revoked_writer_that_keeps_writing_is_contained(tmp_path):
    """A writer that ignores the fence (here: raw sends, as a process that
    never reads its socket would) cannot corrupt the promoted writer: what it
    reports after the revocation is quarantined or ignored."""
    store = KVRestoreStore()
    path = _directory_server(store, tmp_path)
    old = KVRestoreBlockPool(8, enable_caching=True, hash_block_size=4)
    assert old.start_kv_restore(path, ["g0"], restored=False) == 0
    _cache(old, 1, b"h1")
    _cache(old, 2, b"h2")
    out = _Out()
    old.on_step_scheduled(out)
    old.on_step_output_processed(out)

    _wait(lambda: len(_directory(store).entries) == 2)
    new = KVRestoreBlockPool(8, enable_caching=True, hash_block_size=4)
    assert new.start_kv_restore(path, ["g0"], restored=True, revoke=True) == 2
    assert new.cached_block_hash_to_block.get_one_block(b"h2") is not None

    late = old._session
    assert late is not None
    for block_id in (2, 3, 4, 5):  # evict then rewrite: block 2 is adopted
        send_msg(late, {"op": "evict", "block_ids": [block_id]})
        send_msg(late, {"op": "live", "alloc": [block_id], "free": []})
        send_msg(late, {"op": "commit", "blocks": [(block_id, b"x", 4)]})
    _wait(lambda: _directory(store).quarantine >= {2, 3, 4, 5})
    _wait(lambda: set(_polled(new)._quarantine) >= {3, 4, 5})
    assert new.cached_block_hash_to_block.get_one_block(b"h2") is None
    assert new.cached_block_hash_to_block.get_one_block(b"x") is None
    assert {2, 3, 4, 5} <= set(new._quarantine) | new._pending_quarantine


def test_a_client_that_stops_reading_does_not_stall_the_daemon(monkeypatch):
    import vllm.model_executor.model_loader.weight_cache.kv_restore as kv

    monkeypatch.setattr(kv, "DAEMON_SEND_TIMEOUT_S", 0.3)
    store = KVRestoreStore()
    engine_end, daemon_end = socket.socketpair()  # the engine never reads
    first = {
        "cmd": "kv_directory",
        "key": "dk",
        "generations": ["g0"],
    }
    send_msg(engine_end, first)
    threading.Thread(
        target=serve_kv_session,
        args=(store, daemon_end, recv_msg(daemon_end)),
        daemon=True,
    ).start()
    assert recv_msg(engine_end)["status"] == "ok"
    started = time.monotonic()
    with store._lock:  # what any other session's request does to push
        store._push_locked({"op": "quarantine", "block_ids": list(range(3_000_000))})
    assert time.monotonic() - started < 5
    assert store.directory is not None and _directory(store).push is None


@pytest.mark.parametrize("block_size", [16, 64, 128])
def test_standby_warmup_covers_the_replay_batches_of_any_block_size(block_size):
    from vllm.model_executor.model_loader.weight_cache.kv_restore import (
        standby_warmup_shapes,
    )

    counts = [1, 2, 3, 5, 6, 9, 10, 17, 18, 65, 66, 704, 705]
    shapes = standby_warmup_shapes(
        counts,
        block_size=block_size,
        max_num_seqs=4,
        max_num_batched_tokens=16384,
        max_model_len=4096,
    )
    plain = sorted(n for n, context in shapes if context == 0)
    assert set(counts) <= set(plain)  # what the caller asked for runs as given
    # Every batch a replay can make (up to 4 requests recomputing up to two
    # blocks each) has a warmed size just above it.
    for total in range(1, 2 * 4 * block_size + 1):
        assert min(n for n in plain if n >= total) <= total * 1.15 + 1, total
    # ... also on top of cached context, which never overruns the model length.
    with_context = [(n, c) for n, c in shapes if c]
    assert with_context and all(n + c <= 4096 for n, c in with_context)
    assert {c for _, c in with_context} <= {block_size, 4 * block_size}
    assert len(shapes) < 400  # a few seconds of dummy runs, not minutes
