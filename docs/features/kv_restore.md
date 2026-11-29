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
| The daemon stops reading the engine's reports or closes its session while it runs | The engine stops with `KVRestoreLeaseLost` before its next step, rather than rewrite blocks the daemon still lists |

## Dropping the retained KV cache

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
