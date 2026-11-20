# KV Cache Restore

KV cache restore keeps an engine's KV cache, and the prefix cache over it, alive
across engine restarts and crashes. A restarted engine serves the requests it
shares a prefix with the previous engine from cache instead of recomputing
them, and it starts without reloading the weights. It builds on
[Preload](preload.md): the `vllm preload` weight cache daemon already keeps the
weights of each GPU in memory, and with KV restore it keeps the KV cache as
well.

!!! note
    KV restore needs CUDA (it uses CUDA virtual memory allocations exported as
    file descriptors) and `--load-format ipc_cache`. It is off by default.

## Quick start

Launch the daemons and an engine that uses them, as for
[Preload](preload.md#quick-start), and turn on KV restore in the loader
configuration:

```bash
vllm preload --model Qwen/Qwen3-0.6B

vllm serve Qwen/Qwen3-0.6B \
    --load-format ipc_cache \
    --model-loader-extra-config '{"kv_restore": true}'
```

The engine allocates its KV cache as one allocation and hands it to its GPU's
daemon. If the engine process is killed, even with `kill -9`, the daemon keeps
the memory. Start the engine again with the same command: it maps the same
memory without clearing it and imports the prefix cache of the previous engine,
so its first request that shares a prefix with an earlier one is a cache hit.
Prefix caching must be enabled (the default).

## What survives

The restarted engine keeps:

- The KV cache memory of every GPU, as long as the daemon runs.
- The prefix cache: the hashes of the blocks whose KV was completely written.
  The scheduler reports each block to the daemon of the first GPU once the step
  that wrote it has finished, and retracts it before its memory is reused.
- Blocks that the previous engine had allocated but not committed when it died
  are not in the directory: their content may be incomplete, so the new engine
  never imports them.

What does not survive:

- The KV cache if the daemon stops or is restarted, or if the GPU is reset.
- The KV cache if the engine's weights or KV cache layout changed: model,
  revision, quantization, RoPE parameters, dtype, KV cache dtype, block size,
  parallelism or vLLM version. The daemon drops the old cache and the engine
  starts with an empty one.
- Running requests. Requests in flight when the engine died are lost.
  Clients retry them, and a retry shares its prompt with the cache.

The block hashes must be stable across restarts. The default `sha256` hash is.
With another hash function such as `xxhash`, set `PYTHONHASHSEED` to the same
value for every engine.

## Limits

- **One writer at a time.** The first engine on a GPU holds the KV cache. A
  second engine that starts while the first still runs does not restore: it
  runs with its own KV cache.
- **Fixed KV cache size.** KV restore turns the [extensible KV cache](../configuration/optimization.md)
  off by itself, because a restorable KV cache is one allocation held by the
  daemon. The engine sizes its KV cache like the one the daemon holds. Passing
  `--enable-extensible-kv-cache` together with `kv_restore` is an error.
- **No sleep mode.** KV restore cannot be combined with [sleep mode](sleep_mode.md).
  It cannot be combined with aux outputs such as routed experts either: the
  restored blocks have no recorded outputs.
- **Validation.** The end-to-end tests run on one GPU (tensor parallel size 1).
  With more GPUs each one has its own pool, and the prefix cache directory is
  kept by the daemon of the first one.

## Failure modes

| What happens | Result |
| --- | --- |
| No daemon is running when the engine starts | The engine logs a warning and runs without restore |
| Another engine already holds the KV cache | The engine runs without restore |
| The weights or KV layout differ from the daemon's | The daemon drops its old cache; the engine starts with an empty KV cache |
| The engine is killed while decoding | The next engine restores the committed blocks only |
| The daemon stops while the engine runs | The engine keeps serving, and there is nothing to restore after it exits |
| The daemon stops reading the engine's reports, closes its session or revokes it (a standby was promoted) | The engine stops with `KVRestoreLeaseLost` before its next step, rather than rewrite blocks the daemon still lists |
| A request reaches a standby that is not promoted | The standby rejects it |
| No writer's KV cache appears within `kv_restore_wait_s` | The standby fails to start |

## Warm standby

An orchestrator that wants a faster failover than a restart can run a *standby*
engine next to the writer on the same GPU and promote it when the writer dies.
The standby maps the writer's KV cache and the daemon's weights, so it needs
almost no extra GPU memory, and it can be fully initialized and warmed up
before it is needed. Start it with the role set in the loader configuration:

```bash
vllm serve Qwen/Qwen3-0.6B \
    --load-format ipc_cache \
    --model-loader-extra-config '{"kv_restore": true, "kv_restore_role": "standby"}'
```

| Key | Default | Description |
| --- | --- | --- |
| `kv_restore_role` | `"writer"` | `"standby"` maps the writer's KV cache without writing it and takes no lease. |
| `kv_restore_wait_s` | `1800` | How long a standby waits at startup for the writer to create its KV cache. |

A standby serves nothing until it is promoted: it rejects requests, because its
scheduler would write into blocks the writer is serving from. The orchestrator
drives it with engine utilities (`collective_rpc` on the workers, `engine_core`
calls on the engine core):

- `kv_restore_warmup(token_counts)` runs dummy forward passes at the given batch
  sizes without writing any KV block, so the first requests after promotion do
  not pay for kernel compilation. The batch sizes should cover the requests that
  the writer has in flight; the dummy runs also cover them on top of cached
  context.
- `kv_restore_promote(timeout_s, quarantine_grace_s=2.0)` makes every worker take
  over its GPU's KV cache at once, revoking the old writer without waiting for
  it (it may be frozen), and has the engine adopt the committed prefix cache.
  It returns the number of adopted blocks and can be repeated.
- `kv_restore_release_quarantine()` ends the quarantine of the blocks the old
  writer might still write, once the orchestrator knows that its GPU work has
  stopped.

A revoked writer is fenced: the daemon closes its session, and the writer stops
with `KVRestoreLeaseLost` before its next step instead of writing on.

When a standby is promoted, the blocks the old writer had allocated but not
committed, and the blocks it still evicts or allocates after the revocation, are
quarantined: they stay out of reuse until its session is gone plus
`quarantine_grace_s`. Engine core and worker processes of an engine that uses KV
restore are killed when their parent exits, so a crashed frontend cannot leave a
revoked writer running.

Beyond the [limits](#limits) above, only one writer holds a GPU's KV cache at a
time; standbys never write it. Standby and failover runs have also been done at
tensor parallel size 4.

`vllm preload --kv-drop` makes every daemon in the socket directory free the
KV cache it retains:

```bash
vllm preload --kv-drop [--weight-cache-socket-dir DIR]
```

The command prints one line per daemon and exits with status 0 if every daemon
dropped its cache (or held none), 1 if an engine was still attached to one, and
2 if no daemon could be reached. While an engine is attached, the daemon
refuses; add `--force` to drop its cache anyway. The engine keeps its own
mapping until it exits, but it can no longer report to the daemon. The GPU
memory is released once the daemon and the engines have released it. The next
engine starts with an empty KV cache.

## For developers

The prefix cache is restored through the [block pool hooks and
`import_cached_blocks`](../design/prefix_caching.md#following-the-block-lifecycle).
The daemon-side code is in `vllm/model_executor/model_loader/weight_cache/kv_restore.py`.
