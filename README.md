# kernel-autoresearch

Autonomous kernel optimization research for `sparse_flash_attention_prefill` on Huawei Ascend 950.

The idea: give an AI agent a real Triton kernel and let it experiment autonomously. It modifies the kernel, profiles it with msprof, checks correctness, keeps or discards, and repeats. You wake up to a log of experiments and (hopefully) a faster kernel.

## How it works

The repo has three files that matter:

- **`bench.py`** — fixed harness. Runs correctness check and the kernel loop for msprof to capture. Do not modify.
- **`parse_prof.py`** — fixed parser. Extracts `npu_us_per_iter` from the msprof output directory. Do not modify.
- **`kernel.py`** — the file the agent edits. Contains the Triton kernel, Python launcher, and PyTorch reference. Everything is fair game except `pytorch_dsa_prefill`, which is the fixed correctness reference.
- **`program.md`** — instructions for the agent. Point your agent here and let it go.

The metric is **`npu_us_per_iter`** (NPU microseconds per kernel call, lower is better), measured by msprof directly from the NPU hardware timeline. The CPU-side gather does not appear in the profiling data and is automatically excluded.

## Prerequisites

A Huawei Ascend 950 NPU with the CANN toolkit installed. The following must be available in your environment before running:

- CANN toolkit (driver, runtime, compiler) — from [hiascend.com](https://www.hiascend.com/software/cann)
- `torch-npu` — PyTorch adapter for Ascend
- `triton-ascend` — Triton compiler backend for Ascend
- `msprof` — profiling tool, included with CANN

Then install the remaining Python dependencies:

```bash
pip install einops numpy pytest torch
```

## Quick start

```bash
# 1. Verify NPU is accessible
python -c "import torch_npu; print(torch_npu.npu.is_available())"

# 2. Compile-only sanity check (no NPU required)
TRITON_COMPILE_ONLY=1 python bench.py

# 3. Full correctness + profiling run
COMMIT=$(git rev-parse --short HEAD)
msprof --application="python bench.py" --output=./prof/${COMMIT}/ > run.log 2>&1
python parse_prof.py ./prof/${COMMIT}/ >> run.log
grep "^npu_us_per_iter:\|^correctness:" run.log
```

## Running the agent

Spin up Claude Code (or any capable coding agent) in this directory and prompt:

```
Have a look at program.md and let's kick off a new experiment!
```

The `program.md` file is the agent's instruction set. It sets up a branch, establishes a baseline, and then loops forever: modify → profile → compare → keep or discard.

## Project structure

```
bench.py        — correctness check + kernel loop for msprof (do not modify)
parse_prof.py   — msprof output parser, outputs npu_us_per_iter (do not modify)
kernel.py       — Triton kernel + launcher (agent modifies this)
program.md      — agent instructions
pyproject.toml  — Python dependencies
```

## Design choices

- **Single file to modify.** The agent only touches `kernel.py`. Diffs are small and reviewable.
- **Hardware-accurate timing.** msprof measures actual NPU execution cycles, not wall-clock. The CPU-side gather (a known bottleneck) is invisible to msprof, so moving it to NPU is naturally rewarded.
- **Fixed correctness reference.** `pytorch_dsa_prefill` in `kernel.py` is the ground truth. Any experiment that fails the allclose check is discarded regardless of speed.
- **Self-contained.** No distributed setup, no complex configs. One NPU, one kernel, one metric.

## Optimization scope

The agent can modify three layers, in order of escalation:

1. **`kernel.py`** — Triton kernel and launcher. Fastest iteration loop. Start here.
2. **`../triton-ascend/`** — Ascend-adapted Triton compiler (frontend passes, tiling, sync scheduling, double-buffering). Requires a rebuild (`make -C ../triton-ascend install`) when changed.
3. **`../triton-ascend/third_party/ascend/AscendNPU-IR/`** — BishenIR backend compiler (C/V pipeline overlap, memory planning, layout transforms, sync solver). Requires a deeper rebuild.

The kernel docstring in `kernel.py` lists the known bottlenecks. The highest-impact one at the kernel level is the **CPU-side gather**: the launcher currently gathers K workspaces on the host and transfers them to NPU. The `_gather` Triton JIT function in `kernel.py` is scaffolding for moving this work onto the NPU. Other kernel avenues: block size tuning, Triton compilation flags (`enable_mixed_cv`, `multibuffer`, `inject_barrier_all`), workspace layout, and the C→V domain crossing pattern.

At the compiler level, key opportunities are in `CVPipelining.cpp` (Cube/Vector overlap), `DAGSync.cpp` (sync scheduling), and the `AutoSchedule/` tiling strategies.
