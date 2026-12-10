### Motivation.

**The problem.** When a vLLM engine restarts, it loses everything it had learned about recent prompts.

A serving engine keeps the attention state of recent prompts in its KV cache. With prefix caching, a new request that starts with the same text (a long system prompt, a chat history, a shared document) reuses that state instead of computing it again. On a busy server this cache is what keeps time-to-first-token low.

Engines restart for ordinary reasons: a crash, an out-of-memory kill, a node drain, a rolling upgrade. Fast Start (`#54921`, `vllm preload` in `#56680`, tracker `#56049`) already makes the restart itself cheap: a small daemon keeps the model weights in GPU memory, and the new engine maps them instead of loading them from disk. But the KV cache is still thrown away. The restarted engine starts cold, so every request that arrives in the next minutes computes its whole prompt again, at the moment when traffic that queued up during the outage is arriving all at once.

**The idea.** The weight-cache daemon already outlives the engine on the same GPU. If it also kept the engine's KV memory, the next engine could map the same memory and carry on with the old prefix cache. No KV is copied to the CPU, written to disk or recomputed; the bytes never leave the GPU.

**What this RFC proposes (v1, "restart survival"):**

- The KV cache and the prefix cache survive an engine restart, including a crash or `kill -9`, as long as the `vllm preload` daemon keeps running.
- It is opt-in. Nothing changes for anyone who does not turn it on.
- Only one engine writes to a given KV pool at a time.
- It needs no orchestrator: a plain `vllm serve` restarted by a script or by Kubernetes gets it.

A second step, a warm standby engine that takes over from a failed one within about a second, already works in a prototype. It is summarised at the end and would get its own RFC.

Related work we know of, and how it differs:

- The Fast Start tracker (`#56049`) has no KV item. Its open "Supervised restarts" item (restart only the engine while the daemon keeps the weights) is complementary: a supervised restart with KV persistence on would keep the prefix cache too.
- KV offloading and connectors (RFC `#19854`, LMCache, Mooncake, NIXL) copy KV to another tier and back. `#50265` (merged) recomputes the KV of unfinished requests on engines that survived a fault.
- Engine snapshots and process checkpoints (`#51360`, `#62570`, `#64186`, merged) restore a process checkpointed on purpose, not the KV of one that crashed. `#57810` (merged) keeps an offloaded KV tier across pause and sleep, not a restart. The RL fault-tolerance RFC (`#69590`, open) re-syncs weights; it keeps no KV.

Naming: vLLM already uses "KV restore" for copying offloaded KV back from CPU to GPU. To avoid confusion this RFC calls the feature *KV persistence* (the KV cache persists across an engine restart). Code identifiers such as the `kv_restore` loader option keep their current names for now; we are happy to rename them if reviewers prefer.

If we missed an existing mechanism, please point us to it.

### Proposed Change.

#### How it works

1. **The daemon holds the KV memory as file descriptors.** Each worker allocates its KV cache as one fd-shared CUDA VMM allocation and passes the fd to its GPU's daemon, which keeps the memory alive after the engine exits. The daemon makes no CUDA calls for KV.
2. **The open connection is the writer lease.** When the engine dies, for any reason, the daemon sees end-of-file and releases the lease, but keeps the fds.
3. **The daemon keeps a directory of the prefix cache**, streamed by the scheduler to worker 0's daemon. A block is **committed** only after the step that wrote it has its output processed (vLLM marks blocks cached at schedule time, before the GPU writes them; async scheduling included). An **evict** is sent before a cached block can be reused. Reports go in one batched send per step, before the step is dispatched, with a timeout.
4. **The next engine maps the same memory and imports the directory.** An engine with the same layout key re-attaches the pool without zero-filling it and imports the directory as cached free blocks with `BlockPool.import_cached_blocks`. Its first request hits the old prefix cache.
5. **The engine fails closed.** If the session to a running daemon is lost, the engine raises `KVRestoreLeaseLost` before its next step instead of rewriting blocks the daemon still lists. If the daemon is gone, nobody can import the pool, so the engine keeps serving without restore.

#### User-facing API

```bash
vllm preload --model MODEL                       # the daemon, as today
vllm serve MODEL --load-format ipc_cache \
  --model-loader-extra-config '{"kv_restore": true}'
```

If the daemon is unreachable or busy, the engine logs a warning and starts with a normal KV cache. Prefix caching must be on (the default).

`vllm preload --kv-drop [--force]` (part of v1) asks the running daemons to drop their pools; exit code 0 if all did (or held none), 1 if an engine still held one, 2 if no daemon was reachable. With `--force` a running engine keeps its mapping, but its later reports are ignored.

#### Daemon protocol

New messages on the daemon's existing Unix socket; each KV session runs on its own thread, so the daemon keeps serving weights.

| Message | From | Payload | Reply |
|---|---|---|---|
| `kv_attach` | worker | `key`, `nbytes`, `num_blocks` | `restore` (+ fd, `generation`, `size`), `fresh`, or `busy` |
| `kv_deposit` | worker, after `fresh` | `size` + the fd (SCM_RIGHTS) | `ok` + `generation` |
| `kv_directory` | scheduler | directory key, every worker's `generation` | `ok` + entries, or `busy` |
| `commit` | scheduler | `[(block_id, block_hash, num_tokens)]` | none (ordered stream) |
| `evict` | scheduler | `[block_id]` | none |
| `clear` | scheduler | (`reset_prefix_cache`) | none |
| `kv_probe` | worker | none | pool size, block count, leased or not |
| `kv_drop` | CLI | `force` | `ok`, or `busy` while an engine holds the lease |

The `kv_attach` and `kv_directory` connections stay open; their end-of-file ends the lease. `commit`, `evict` and `clear` travel on the `kv_directory` connection.

#### The layout key

A pool is reused only if everything that decides what its bytes mean is identical: the worker's key hashes the weight cache's `WeightCacheKey` (checkpoint, quantization, dtypes, vLLM version, parallel layout, ...), the resolved KV cache layout (`#51718`), the backing size, block count, KV cache tensors and groups. The directory key is the block-hash seed (`NONE_HASH`), block count and hash block size. With TP, the directory is imported only if every worker re-attached its own pool (the daemon checks all pool generations). A restarted engine pins its block count to the held pool's.

#### Failure modes

| Case | What happens |
|---|---|
| Engine crashes (any signal, OOM, `kill -9`) | Lease released; pool and directory kept. Uncommitted blocks are never imported. |
| Layout key differs (new model, dtype, block count, ...) | The daemon drops the old pool; the engine starts fresh. |
| A second engine attaches while a writer is alive | `busy`: it runs with a private KV cache and no restore. |
| Some TP worker got a fresh pool | Generations do not match; nothing is imported. |
| Block-hash seed changed (`xxhash` without a fixed `PYTHONHASHSEED`) | Directory key differs; nothing is imported. The default `sha256` has a fixed seed. |
| Daemon stops or restarts | All pools dropped. A running engine keeps its mapping and serves without restore. |
| Daemon stops reading reports, or closes the session | `KVRestoreLeaseLost` before the next step. |
| Graceful engine shutdown | The pool is kept; `--kv-drop` frees it. |

#### Engine changes

Small, and inert unless KV persistence is on:

- **KV backing allocation** builds on the existing fd export path (`#66674`, and `#68210`, which added `VmmDriver.export_fd` / `import_fd` and the fd-shared `VmmAllocation`; both merged). v1 adds no export mechanism: it passes a caller-supplied allocator to `allocate_kv_cache` (the `allocate=` callback of the extensible KV cache, `#56492`) and backs it with one `VmmAllocation`.
- **BlockPool hooks.** Callbacks for blocks allocated, released, cached and evicted, and the step boundaries `on_step_scheduled(output)` and `on_step_output_processed(output)`, which the scheduler calls. A `KVRestoreBlockPool` subclass uses them; restore selects it through a `block_pool_cls` cache config field, with no CLI flag.
- **`BlockPool.import_cached_blocks(block_hashes, block_ids, num_tokens)`** registers existing KV as normal cached free blocks.
- **Startup memory check.** The pool the daemon holds for this engine counts as free memory, because it becomes this engine's KV cache.
- **Warmup on a restored cache.** The V2 model runner's kernel warmup writes KV blocks 1..N, which would overwrite restored prefix blocks. v1 redirects block-table writes to the null block during warmup (`preserve_serving_state`, as the elastic EP warmup does), so kernels still compile.

#### Interaction with the extensible KV cache

The extensible KV cache (`#56492`, default on CUDA) grows each engine's cache from free memory, but a restorable cache must be one daemon-held allocation that a restarted engine maps at the same size. So `kv_restore` turns the extensible KV cache off (logged), and an explicit `--enable-extensible-kv-cache` with it is an error; default flags work. Composing the two is a follow-up (see the questions).

#### Why not KV events?

KV events (`BlockStored` / `BlockRemoved`, and the snapshots proposed in `#50134`, open) fire at schedule time, before the GPU writes; carry hashes, not block ids; and go over pub/sub, which may drop messages. The directory needs commit-after-write and evict-before-reuse on one ordered stream.

#### Compared with offloading and connectors

Complementary. Offloading, LMCache, Mooncake and NIXL copy KV to CPU, disk or a remote store and copy it back per hit, and keep only what was stored before a crash; they work across GPUs and nodes and beyond HBM. KV persistence keeps everything committed before the crash in the same GPU memory and maps it at startup with no copy, but only on the same GPU and within the HBM pool. A connector still sees ordinary blocks, so an offload tier can sit behind a restored cache.

#### Results

- **Restart end to end (Qwen3-0.6B, TP1):** a `vllm serve` is killed mid-stream; a new `vllm serve` on the same daemon, with default flags, reports cached tokens on its first request, and its greedy outputs match the pre-crash and a disk-loaded server's. The five `vllm serve` end-to-end tests (restart with fixed and default KV size, `--kv-drop`, standby promotion, fencing) pass on the current stack.
- **Standby stall (Qwen3-0.6B, TP2, one node):** 0.17 to 0.26 s in 35 of 36 trials. In the remaining trial the engine was promoted 0.15 s after the fault, but the orchestrator took 1.8 s to route to it again, so the stall was 2.17 s. The stall is how long streams that were generating when the active engine was killed stop producing tokens before the promoted standby continues them.
- **Standby, large model (Qwen3-235B-A22B-FP8 on B200, TP4, one node, through NVIDIA Dynamo, `ai-dynamo/dynamo#15954`, open):** stall 0.72 to 1.05 s in 18 of 20 trials; in the other two the stall began 11 to 13 s after the fault, which we have not explained yet. Requests queued at the fault wait longer, because the frontend holds them until the promoted engine registers: the first new request got its first token 8.3 to 9.1 s after the fault in 15 of 18 trials (median 8.6 s, extremes 7.1 and 13.3 s).

Exact-output checks after a restart run with `VLLM_BATCH_INVARIANT=1`, as `tests/AGENTS.md` asks: without it, a prefill that hits the prefix cache and a cold prefill can differ numerically and flip a greedy token. We see the same flips on unmodified upstream main, and per-step logprobs show the restored KV itself is exact.

A restart still pays for process start, engine init and CUDA graph capture; KV persistence removes the weight load and the prompt recomputation, not those, so we do not claim a faster time to ready. Multi-node runs (TP8, TP16) are being re-measured; they are not needed to evaluate v1.

#### Limits in v1

- Opt-in, only with `--load-format ipc_cache` and a running daemon. CUDA only.
- The extensible KV cache is off when restore is on.
- Sleep mode is refused with restore, and so are aux outputs such as routed experts (restored blocks have no recorded outputs).
- Blocks with several cache-group hashes (overlaid hybrid groups) restore only their primary hash.
- A retained pool keeps its GPU memory until a matching engine attaches, `--kv-drop` drops it, or the daemon stops.
- Restart is tested end to end at TP1 (TP generations by unit tests); standby at TP2 and TP4.

#### Phase 2: warm standby (separate RFC)

A standby engine, loaded and warmed on the same GPUs and mapping the writer's KV pool without writing it, takes over when the writer dies. The prototype (eight PRs on top of v1) adds a standby role (`kv_restore_role: standby`), a `kv_restore_promote` engine utility that revokes the old writer and imports the committed directory, quarantine of blocks the old writer may still touch, fencing so a revoked writer fails closed, and a warmup that writes no KV. It needs more API (the promote call, its interaction with fault tolerance such as `#44428` and `#46370`, the extensible KV cache question), so it would follow once v1 is settled.

#### PR plan (v1, in stacking order)

Each PR is at most about 300 source lines.

1. `up/vllm-restart/02-block-pool-hooks`: [Core] BlockPool lifecycle hooks and a selectable block pool class
2. `up/vllm-restart/03-prefix-cache-import`: [Core] Add BlockPool.import_cached_blocks for KV produced outside the scheduler
3. `up/vllm-restart/04-kv-restore-daemon-store`: [Feature] Weight cache daemon: hold KV cache memory and a prefix directory for KV persistence
4. `up/vllm-restart/05-kv-restore-engine-session`: [Feature] KV persistence: the engine's KV session, prefix directory stream and BlockPool subclass
5. `up/vllm-restart/06-kv-restore-engine-wiring`: [Feature] Weight cache: keep the KV cache and prefix cache across engine restarts
6. `up/vllm-restart/07-preload-kv-drop`: [Feature] vllm preload: add --kv-drop to release the KV cache retained for KV persistence
7. `up/vllm-restart/08-kv-restore-warm-kernels`: [Bugfix] KV persistence: warm kernels on a restored KV cache with writes on the null block
8. `up/vllm-restart/09-kv-restore-restart-e2e`: [Test] KV persistence: end-to-end `vllm serve` crash and restart
9. `up/vllm-restart/10-kv-restore-fail-closed`: [Bugfix] KV persistence: batch daemon reports and fail closed on a lost lease
10. `up/vllm-restart/11-preload-kv-drop-e2e`: [Test] KV persistence: end-to-end `vllm preload --kv-drop`

Two small independent `vllm preload` bugfixes go in separately: cap the daemons' CPU threads like engine workers, and honor `--disable-custom-all-reduce` in the daemons.

### Feedback Period.

Two weeks.

### CC List.

liusy58, Isotr0py, njhill, heheda12345, WoosukKwon, orozery

### Any Other Things.

Questions we would like input on:

- Should KV persistence stay in `--model-loader-extra-config`, or become its own flag (for example `--kv-restore`)?
- Should the BlockPool callbacks be methods on a subclass, as proposed, or a listener object?
- Should graceful shutdown keep the pool (proposed) or drop it by default?
- Should `--kv-drop` be a `vllm preload` flag (proposed) or an HTTP route next to the daemon's `/health` (`#58552`)?
- How should KV persistence compose with the extensible KV cache (`#56492`)? Today restore turns it off, and a standby needs a fixed, shared KV size. Should restore define a fixed-size mode of the extensible cache, or keep a separate allocation path?

The prototype and this write-up were prepared with AI assistance; we have reviewed and tested them.

### Before submitting a new issue...

- [x] Make sure you already searched for relevant issues, and asked the chatbot living at the bottom right corner of the [documentation page](https://docs.vllm.ai/en/latest/), which can answer lots of frequently asked questions.
