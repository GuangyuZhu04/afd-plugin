# vLLM 0.34 Flash bring-up: the SparseFlashMla metadata size fix

Running the board acceptance on this branch failed in two places for one
reason: the SparseFlashMla metadata buffer was sized from a constant that is
wrong on this die. This directory holds the fix, the evidence, and the full
bring-up report.

## Result after the fix

`run_ascend950.sh all` completes with `exit-status.tsv` = `passed 0`:

```
Running meta         35 passed
Running capabilities (DSA buffer CPU check)
Running attention    HcPre/HcPost roundtrip + SAS producer/consumer at 1/2/4/8 heads
Running hccl-pair    2 ranks
Running hccl-group   8 ranks
Running small-1      passed
Running small-65     passed
Running flash-1      passed
Running flash-64     passed
Running flash-4096   passed
Running model        acceptance_passed=True, 10/10 correct answers
Running verdict      passed
```

The model run answers 19-28 with `finish_reason=stop`, 8 UMDK ranks,
4 MXFP4 executors:

```json
"umdk": {"attention": [0,1,2,3], "ffn": [4,5,6,7], "mxfp4": [4,5,6,7]}
```

Evidence: `/mnt/xds/sfs/z00952334/v034-results/flash-all.0AswDkFG/`

## The defect

`vllm_ascend/attention/dsa_v1.py` sized the SAS metadata buffer with
`SPARSE_FLASH_MLA_METADATA_BUFFER_SIZE = 2048`. The CANN producers
(`cann_ops_transformer.*sparse_flash_mla_metadata`) expose **no**
`metadata_size` argument and derive their output length from the die core
counts:

```
((9 * cube_core_num + 8 * vector_core_num + 1023) // 1024) * 1024
```

On this host (`cube=32, vector=64`) that is `9*32 + 8*64 = 800 -> 1024`. The
buffer was 2048, so the assignment

```
output[: self.sas_metadata_buffer_size] = sas_metadata
RuntimeError: The expanded size of the tensor (2048) must match the
existing size (1024)
```

broke every request. The 2048 constant is not wrong for every SKU -- a die
with more cores rounds up to 2048 -- it is simply not derivable, so it should
not be a constant.

## The fix

`sas_metadata_size.patch` (applies to `vllm_ascend/attention/dsa_v1.py` with
`patch -p1`) does two things, because there are two callers:

1. **Ask the producer** when the buffer is sized, via its own
   `_get_smla_metadata_size` helper. That covers the serving path, where the
   builder lives on the NPU.
2. **Adapt at assignment** when the published length differs. That covers the
   CPU capabilities check, which cannot know the device length in advance.

Both paths reallocate only when the length changes, so the steady state keeps
a stable buffer address -- the captured-graph path depends on that.

The test-side half of the same defect is fixed in `c24db8a`, which replaced a
hardcoded `if raw.shape != (2048,)` in `tests/npu/umdk_flash_board.py` with the
contract that actually holds: int32 and a length that is a whole number of
1024-word blocks.

## Applying it

```bash
# against an installed vllm-ascend (the file lives in site-packages)
cd <venv>/lib/python3.12/site-packages
patch -p1 < sas_metadata_size.patch
```

This edits the installed wheel, so a run is **pinned wheel + patch**, not
pristine `7dcdb690`. Record that alongside any result taken with it.

## Caveats worth carrying forward

- The `all` run reported `shutdown.status = "forced"` on the attention role:
  six processes were force-killed at teardown, and two FFN workers logged
  `Outstanding UMDK transaction during shutdown` on SIGTERM. `cleanup` still
  reports `passed` and the dies were released, but this is a faster shutdown
  path than the single-stage `model` run, which reported `graceful`.
- See `BRINGUP-REPORT.md` for the environment traps that cost real time:
  the recipe strips proxy env so cmake/libcurl stalls at 0 bytes silently, a
  per-rank `507033` after a passing `hccl-pair` is our own residue, and
  `setup.log` is not a liveness signal during the ACLNN compile.
