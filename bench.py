"""
Benchmark harness for sparse_flash_attention_prefill on Ascend 950.

Do NOT modify this file — it is the fixed correctness and profiling target.

Usage
-----
Standard benchmark (correctness + kernel loop for msprof):

    COMMIT=$(git rev-parse --short HEAD)
    msprof --application="python bench.py" --output=./prof/${COMMIT}/ > run.log 2>&1
    python parse_prof.py ./prof/${COMMIT}/ >> run.log
    grep "^npu_us_per_iter:\\|^correctness:" run.log

Op analysis mode — detailed per-kernel hardware metrics via msprof op:

    COMMIT=$(git rev-parse --short HEAD)
    MSPROF_OP=1 msprof op --kernel-name=sparse_flash_attention_prefill_kernel_cvpipe \\
        --application="python bench.py" --output=./prof_op/${COMMIT}/

    Runs a single representative shape with fewer iterations so msprof op
    can report pipeline utilisation, memory access patterns, and stall breakdown
    for the kernel. Use this when investigating why an experiment is slow.

Compile-only mode (no NPU required, shape/correctness check only):

    TRITON_COMPILE_ONLY=1 python bench.py

Notes
-----
- pytorch_dsa_prefill is the fixed correctness reference. Do not modify it.
- msprof captures NPU execution time only; the CPU-side gather in the kernel
  launcher does not appear in the profiling data.
- Warmup and benchmark iterations are both captured by msprof.
  parse_prof.py averages over all captured kernel records.
"""

import os
import math
import random
import torch

from kernel import triton_sparse_flash_attention_prefill, pytorch_dsa_prefill

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

WARMUP_ITERS       = 5
BENCH_ITERS        = 20
SPARSE_BLOCK_COUNT = 1024
SCALE              = 1.0 / math.sqrt(512)
DTYPE              = torch.bfloat16
ATOL               = 1e-2
RTOL               = 1e-2

# Benchmark shapes: (batch, q_seq_len, k_seq_len, head_num, kv_lora_rank, qk_rope_head_dim)
BENCH_SHAPES = [
    (1,  4096, 2048, 16, 512, 64),
    (2,  4096, 2048, 16, 512, 64),
    (8,  1024, 2048, 16, 512, 64),
    (16, 1024, 2048, 16, 512, 64),
]

# Correctness shapes — subset, smaller for speed
CORRECTNESS_SHAPES = [
    (1, 1024, 2048, 16, 512, 64),
    (2, 1024, 2048, 16, 512, 64),
]

# Op-analysis shape — single representative shape used when MSPROF_OP=1.
# Chosen to be large enough to stress all pipeline stages.
OP_ANALYSIS_SHAPE   = (1, 4096, 2048, 16, 512, 64)
OP_ANALYSIS_WARMUP  = 3
OP_ANALYSIS_ITERS   = 5

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)


def _make_inputs(batch, q_seq_len, k_seq_len, head_num, kv_lora_rank, qk_rope_head_dim,
                 device, dtype):
    _set_seed(42)
    query      = torch.randn(batch, q_seq_len, head_num, kv_lora_rank,     device=device, dtype=dtype)
    query_rope = torch.randn(batch, q_seq_len, head_num, qk_rope_head_dim, device=device, dtype=dtype)
    key        = torch.randn(batch, k_seq_len, 1,        kv_lora_rank,     device=device, dtype=dtype)
    key_rope   = torch.randn(batch, k_seq_len, 1,        qk_rope_head_dim, device=device, dtype=dtype)
    value      = key.clone()
    idxs = random.sample(range(k_seq_len), SPARSE_BLOCK_COUNT)
    topk_indices = torch.tensor(
        [idxs] * (batch * q_seq_len),
        device=device, dtype=torch.int32,
    ).reshape(batch, q_seq_len, 1, SPARSE_BLOCK_COUNT)
    return query, key, value, topk_indices, query_rope, key_rope


def _npu_sync():
    if hasattr(torch, 'npu') and torch.npu.is_available():
        torch.npu.synchronize()


# ---------------------------------------------------------------------------
# Correctness check
# ---------------------------------------------------------------------------

def run_correctness(compile_only: bool) -> bool:
    """Check triton output against pytorch_dsa_prefill reference."""
    print("Correctness:")
    all_pass = True
    for shape in CORRECTNESS_SHAPES:
        batch, q_seq_len, k_seq_len, head_num, kv_lora_rank, qk_rope_head_dim = shape

        if compile_only:
            inputs = _make_inputs(*shape, device="cpu", dtype=DTYPE)
            out = triton_sparse_flash_attention_prefill(*inputs, SCALE)
            expected = (batch, q_seq_len, head_num, kv_lora_rank)
            ok = out.shape == expected
            print(f"  {shape}: {'OK' if ok else 'SHAPE MISMATCH'} (compile-only)")
            if not ok:
                all_pass = False
            continue

        cpu_inputs = _make_inputs(*shape, device="cpu", dtype=DTYPE)
        npu_inputs = tuple(x.npu() for x in cpu_inputs)

        triton_out  = triton_sparse_flash_attention_prefill(*npu_inputs, SCALE)
        pytorch_out = pytorch_dsa_prefill(*cpu_inputs, SCALE)

        ok = torch.allclose(
            triton_out.cpu().float(),
            pytorch_out.float(),
            atol=ATOL, rtol=RTOL,
        )
        print(f"  {shape}: {'PASS' if ok else 'FAIL'}")
        if not ok:
            all_pass = False

    return all_pass


# ---------------------------------------------------------------------------
# Kernel loop (profiled by msprof — no Python timing here)
# ---------------------------------------------------------------------------

def run_kernel_loop():
    """Warmup then benchmark iterations for each shape.

    msprof captures all NPU kernel executions in this function.
    The CPU-side gather is transparent to msprof (host-only work).
    """
    for shape in BENCH_SHAPES:
        batch, q_seq_len, k_seq_len, head_num, kv_lora_rank, qk_rope_head_dim = shape
        print(f"  profiling {shape} ...", flush=True)

        cpu_inputs = _make_inputs(*shape, device="cpu", dtype=DTYPE)
        npu_inputs = tuple(x.npu() for x in cpu_inputs)

        for _ in range(WARMUP_ITERS):
            triton_sparse_flash_attention_prefill(*npu_inputs, SCALE)
        _npu_sync()

        for _ in range(BENCH_ITERS):
            triton_sparse_flash_attention_prefill(*npu_inputs, SCALE)
        _npu_sync()


# ---------------------------------------------------------------------------
# Op analysis loop (MSPROF_OP=1)
# ---------------------------------------------------------------------------

def run_op_analysis_loop():
    """Minimal loop for msprof op --kernel-name analysis.

    Runs OP_ANALYSIS_WARMUP + OP_ANALYSIS_ITERS iterations on a single
    representative shape. msprof op captures per-invocation hardware metrics
    (pipeline utilisation, memory access patterns, stall breakdown) for the
    kernel named on the command line.

    Invocation:
        MSPROF_OP=1 msprof op \\
            --kernel-name=sparse_flash_attention_prefill_kernel_cvpipe \\
            --application="python bench.py" \\
            --output=./prof_op/<commit>/
    """
    shape = OP_ANALYSIS_SHAPE
    print(f"Op analysis shape: {shape}")
    print(f"  warmup={OP_ANALYSIS_WARMUP}  iters={OP_ANALYSIS_ITERS}", flush=True)

    cpu_inputs = _make_inputs(*shape, device="cpu", dtype=DTYPE)
    npu_inputs = tuple(x.npu() for x in cpu_inputs)

    for _ in range(OP_ANALYSIS_WARMUP):
        triton_sparse_flash_attention_prefill(*npu_inputs, SCALE)
    _npu_sync()

    for i in range(OP_ANALYSIS_ITERS):
        triton_sparse_flash_attention_prefill(*npu_inputs, SCALE)
        print(f"  iter {i+1}/{OP_ANALYSIS_ITERS} done", flush=True)
    _npu_sync()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    compile_only = (
        os.getenv("TRITON_COMPILE_ONLY") == "1"
        or os.getenv("TRITON_DISABLE_LINE_INFO") == "0"
    )
    msprof_op = os.getenv("MSPROF_OP") == "1"

    if msprof_op:
        # Op analysis mode: skip correctness, run minimal loop for msprof op
        print("Mode: msprof op analysis")
        run_op_analysis_loop()
    else:
        correctness_ok = run_correctness(compile_only)

        if not compile_only:
            if not correctness_ok:
                print("Correctness FAILED — skipping kernel loop.")
            else:
                print("Kernel loop (profiled by msprof):")
                run_kernel_loop()

        print()
        print("---")
        print(f"correctness: {'pass' if correctness_ok else 'FAIL'}")
