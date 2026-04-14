# kernel-autoresearch

Autonomous kernel optimization research for `sparse_flash_attention_prefill` on Huawei Ascend 950.

The idea: give an AI agent a real Triton kernel and let it experiment autonomously. It modifies the kernel, benchmarks it, checks correctness, keeps or discards, and repeats. You wake up to a log of experiments and (hopefully) a faster kernel.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `apr11`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: Read these files completely before starting:
   - `bench.py` — fixed benchmark harness (correctness + profiling loop). Do not modify.
   - `kernel.py` — primary file to modify. Contains the Triton kernel, Python launcher, and PyTorch reference.
   - `../triton-ascend/` — Ascend-adapted Triton compiler. May be modified when kernel-level changes are insufficient.
   - `../triton-ascend/third_party/ascend/AscendNPU-IR/` — BishenIR backend compiler. May be modified for deep compiler optimizations.
4. **Verify hardware**: Confirm the NPU is accessible:
   ```bash
   python -c "import torch; import torch_npu; print(torch_npu.npu.is_available())"
   ```
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**: Confirm setup looks good, then kick off experimentation.

## Experimentation

Each experiment modifies `kernel.py` and measures end-to-end throughput using `bench.py`.

**What you CAN do:**

*In `kernel.py` (start here — fastest iteration loop):*
- Design Autotune to sweep block sizes: `BLOCK_G`, `BLOCK_SBS`, `BLOCK_K`, `BLOCK_V`; adjust Triton compilation flags including but not limited to: `enable_mixed_cv`, `enable_auto_bind_sub_block`, `multibuffer`, `inject_barrier_all`
- Change workspace memory layout (stride ordering, ND2NZ alignment for power-of-2 efficiency)
- Reorganize QK/SV computation loops (tiling, loop ordering, prefetch)
- Modify the softmax implementation (fused ops, numerical stability)
- Adjust the K nope/rope split strategy or workspace shapes
- Change the score store/load pattern — the current C→V domain crossing is required by Ascend's Cube/Vector pipeline split (Cube unit does matmuls, Vector unit does elementwise), but the dtype and layout of the crossing can be tuned
- Try to maximize the overlapping of Cube/Vector pipelines since the hardware is a C/V heterogeneous architecture
- Adjust `core_num` or the work-per-core partitioning (`bs1_per_core`)
- If no more improvement can be done to the Triton kernel, wire in the `_gather` Triton kernel to move the host-side gather onto the NPU — the current CPU gather (lines ~370-380 in the launcher) is a host-device round-trip and is likely the single highest-impact optimization

*In `../triton-ascend/` (when kernel-level changes are exhausted):*
- **`lib/TritonAffinityOpt/DAGSync.cpp`** — sync scheduling between Cube/Vector ops; reduce unnecessary barriers
- **`lib/TritonAffinityOpt/DAGSSBuffer.cpp`** — double-buffer and scratch-buffer allocation strategy
- **`lib/TritonToLinalg/TritonOpConverter.cpp`** — tiling strategy during Triton→Linalg lowering
- **`python/triton/compiler/compiler.py`** — pass pipeline ordering and configuration
- Any other pass that affects code generation for the kernel

*In `../triton-ascend/third_party/ascend/AscendNPU-IR/` (for deep compiler optimizations):*
- **`bishengir/lib/Dialect/HIVM/Transforms/CVPipelining.cpp`** — Cube/Vector pipeline overlap and latency hiding
- **`bishengir/lib/Dialect/HFusion/Transforms/AutoSchedule/`** — tiling sizes, loop ordering, scheduling strategies (`TilingUtils.cpp`, `ShallowCVSchedule.cpp`, `SingleCubeSchedule.cpp`)
- **`bishengir/lib/Dialect/HIVM/Transforms/PlanMemory.cpp`** / **`OptMemPlanForPipeline.cpp`** — memory hierarchy allocation
- **`bishengir/lib/Dialect/HIVM/Transforms/SyncSolver.cpp`** — fine-grained synchronization
- **`bishengir/lib/Dialect/HIVM/Transforms/ConvertLayout*.cpp`** — data layout transformations (fractal formats, strides)
- Any other pass that affects the execution of `sparse_flash_attention_prefill_kernel_cvpipe`

**What you CANNOT do**:
- Modify `bench.py` — it is the fixed ground truth
- Change the external API of `triton_sparse_flash_attention_prefill` or `pytorch_dsa_prefill`
- Loosen the correctness tolerance (`ATOL=1e-2`, `RTOL=1e-2` in `bench.py`)

**The goal**: Minimize `npu_us_per_iter` while `correctness: pass`.

**Optimization hierarchy** — escalate when the current level is exhausted:

```
kernel.py                    fastest iteration; start here always
    ↓ (blocked)
../triton-ascend/            compiler frontend; rebuilding required (make -C ../triton-ascend)
    ↓ (blocked)
AscendNPU-IR/                backend compiler; deeper rebuild required
```

When modifying the compiler (triton-ascend or AscendNPU-IR), rebuild before benchmarking:
```bash
# Rebuild triton-ascend (and AscendNPU-IR if it was changed)
make -C ../triton-ascend install
```
Then re-install into the active Python environment so `import triton` picks up the changes:
```bash
pip install -e ../triton-ascend --no-build-isolation
```

**Simplicity criterion**: All else equal, simpler is better. A 1% gain that adds 50 lines of hacky code is probably not worth it. Equal throughput with simpler code? Keep it. Removing something and matching or beating the baseline? That's a win.

**The first run**: Always establish the baseline first — run `bench.py` unmodified.

## Ascend hardware notes

- The Ascend NPU has separate **Cube** (matrix multiply) and **Vector** (elementwise) compute units. Moving data between them requires an explicit store-to-SRAM and reload — this is the "domain crossing" pattern in the score store/load. It's not a bug; it's the hardware model.
- **L1 cache reuse**: Data loaded by a Cube op can stay in L1 if no Vector op touches L1 in between. The K_nope split was designed so QK and SV share the same K_nope data in L1 without eviction.
- **ND2NZ DMA**: Ascend's DMA engine works most efficiently with power-of-2 innermost strides. The nope/rope workspace split (512 + 64 = 576 → two separate buffers of 512 and 64) was introduced to give the 512 buffer a power-of-2 stride.
- The number of AI cores is queried at runtime via `driver.active.utils.get_device_properties("npu")["num_aicore"]` — don't hardcode it.

## What is measured

NPU kernel execution time of `sparse_flash_attention_prefill_kernel_cvpipe`,
captured by msprof. The CPU-side gather does not appear in msprof's NPU
timeline and is automatically excluded.

`pytorch_dsa_prefill` is the fixed correctness reference — do not modify it.

## Output format

`bench.py` outputs correctness only. `parse_prof.py` outputs the timing metric.
Both write to `run.log`; check them together:

```
grep "^npu_us_per_iter:\|^correctness:" run.log
```

Example combined `run.log` tail:
```
---
correctness: pass
---
npu_us_per_iter: 1850.40   (80 records / 100 expected iters, 148032.0 us total)
```

`npu_us_per_iter` — NPU microseconds per kernel call, averaged over all shapes and iterations. **Lower is better.**

## Logging results

Log to `results.tsv` (tab-separated, NOT comma-separated). Do not commit this file.

Header + 5 columns:
```
commit	npu_us_per_iter	correctness	status	description
```

1. git commit hash (short, 7 chars)
2. npu_us_per_iter (e.g. 1850.40) — use 0.00 for crashes or correctness failures
3. correctness: `pass` or `FAIL`
4. status: `keep`, `discard`, or `crash`
5. short description of what this experiment tried

Example:
```
commit	npu_us_per_iter	correctness	status	description
a1b2c3d	1850.40	pass	keep	baseline
b2c3d4e	1420.10	pass	keep	move gather to NPU via _gather kernel
c3d4e5f	1890.00	pass	discard	BLOCK_G=32 — worse than baseline
d4e5f6g	0.00	FAIL	crash	BLOCK_V=512 — OOM
```

## Kernel op analysis with msprof op

When an experiment is unexpectedly slow or you want to understand *why* the
kernel behaves as it does, use `msprof op` for detailed per-invocation hardware
metrics: pipeline utilisation, memory access patterns, compute/memory stall
breakdown, and instruction throughput — all scoped to the kernel by name.

```bash
COMMIT=$(git rev-parse --short HEAD)
MSPROF_OP=1 msprof op \
    --kernel-name=sparse_flash_attention_prefill_kernel_cvpipe \
    --application="python bench.py" \
    --output=./prof_op/${COMMIT}/
```

Setting `MSPROF_OP=1` switches `bench.py` to op-analysis mode: it skips
correctness, runs a single representative shape `(1, 4096, 2048, 16, 512, 64)`
for 3 warmup + 5 measured iterations, and exits. This gives msprof op enough
invocations to report stable metrics without a long run.

Key metrics to look for in the msprof op output:

| Metric | What it tells you |
|---|---|
| Cube utilisation | How well QK/SV matmuls are occupying the Cube unit |
| Vector utilisation | Elementwise ops (softmax, LSE accumulation) efficiency |
| L1 cache hit rate | Whether K_nope L1 reuse between QK and SV is working |
| MTE (DMA) stall | Time blocked on ND2NZ transfers — signals alignment issues |
| Pipeline bubble | Cube/Vector synchronisation gaps from domain crossings |

Use these metrics to guide the next experiment, then return to the standard
benchmark loop (`msprof --application=...`) to confirm the improvement.

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/apr11`).

LOOP FOREVER:

1. Look at the git state: current branch/commit
2. Modify `kernel.py` with an experimental idea
3. `git commit`
4. Run under msprof:
   ```bash
   COMMIT=$(git rev-parse --short HEAD)
   msprof --application="python bench.py" --output=./prof/${COMMIT}/ > run.log 2>&1
   ```
5. Parse profiling results:
   ```bash
   python parse_prof.py ./prof/${COMMIT}/ >> run.log
   ```
6. Check: `grep "^npu_us_per_iter:\|^correctness:" run.log`
7. If grep output is empty → the run crashed. Run `tail -n 50 run.log` to diagnose. Fix dumb bugs and retry; give up after a few attempts.
8. If `correctness: FAIL` → treat as crash: log it and `git reset --hard HEAD~1`
9. If `parse_prof.py` exits with ERROR → msprof may not have run correctly; check `run.log` for the msprof error output
10. Record results in `results.tsv`
11. If `npu_us_per_iter` decreased (faster) → keep the commit (advance the branch)
12. If `npu_us_per_iter` is equal or higher (slower) → `git reset --hard HEAD~1`

**Timeout**: If `bench.py` runs longer than 15 minutes, kill it and treat it as a crash.

**Crashes**: If it's a dumb bug (typo, missing import, shape mismatch), fix and re-run. If the idea is fundamentally broken, log `crash` and move on.

**NEVER STOP**: Once the experiment loop has begun, do NOT pause to ask the human if you should continue. The human may be asleep. You are autonomous. If you run out of ideas, think harder — re-read the kernel docstring for bottleneck hints, sweep block sizes systematically, try combining previous near-misses. The loop runs until the human interrupts you, period.
