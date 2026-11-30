# vLLM 0.34 / UMDK async-transport bring-up on Ascend 950 — result

**Verdict: the UMDK transport stack works on vLLM 0.34 — 8-rank HCCL, the four
`afd_async_*_arch35` operators, and a 4096-row Flash numerical roundtrip all pass.
Serving DeepSeek-V4-Flash is blocked by a separate SparseFlashMla metadata sizing
defect whose 2048-int32 assumption cannot be met on a die whose core counts make
the CANN producer return 1024.**

Date: 2026-11-30 · Host: shared Ascend 950 (8 dies, device 0-7) · Container: `afd-flash-v034`

---

## 1. Stage table

| Stage | Result | One-line reason |
| --- | --- | --- |
| `setup source` | **PASS** (rc=0) | vLLM 0.34.0, vLLM-Ascend `7dcdb690`, DeepEP `25b5153`, plugin `b01e6d8` all built from pinned commits |
| `preflight` | **PASS** | 35 tests passed; native 0.34 builder selects `SAS=2048`/`QLI=1024` for the DSA metadata builders |
| `hccl` | **PASS** | `HcclAllreduce passed` on all 8 ranks at `world_size=8` (pair and group) |
| `roundtrip` | **PASS** | `small` 1/65 rows and `dsv4-flash` 1/64/4096 rows, five substages, clean teardown |
| `attention` | **FAIL** | `SparseFlashMla producer torch.Size([1024])/torch.int32, expected INT32[2048]` — test fixture hardcodes 2048 |
| `model` | **FAIL** | **The same sizing defect in the real serving path** (`dsa_v1.py:1777`); all ten requests HTTP 500 |

`qualify`/all was not run to completion because `all` stops at the first failing
stage; each stage above was run as its **own invocation** with its own results
directory and `exit-status.tsv`.

---

## 2. The defect

### Code path (vLLM-Ascend `7dcdb690`, installed wheel)

```python
# vllm_ascend/attention/dsa_v1.py
# 103
SPARSE_FLASH_MLA_METADATA_BUFFER_SIZE = 2048
SAS_METADATA_BUFFER_SIZE = 1024

# 814-823  buffer size chosen by which metadata op the cache plan selects
self.sas_metadata_buffer_size = (
    SPARSE_FLASH_MLA_METADATA_BUFFER_SIZE
    if sas_plan.get_dsa_sparse_attn_metadata_op() in (
        sparse_flash_mla_metadata, mixed_quant_..._fp8, mixed_quant_..._turboquant)
    else SAS_METADATA_BUFFER_SIZE
)

# 889-890
self.sas_metadata_buffer = torch.zeros(self.sas_metadata_buffer_size, dtype=torch.int32, ...)

# 1777   <- first inference request dies here
output[: self.sas_metadata_buffer_size] = sas_metadata
```

Precisely: **`self.sas_metadata_buffer_size` (set at 814-823) is 2048**, and line
1777 assigns the producer's output into that slice. Line 1777 does not reference
the module constant directly.

### The producer cannot be told what size to make

```
sparse_flash_mla_metadata(int num_heads_q, int num_heads_kv, int head_dim, *,
    Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_ori_kv=None, Tensor? cu_seqlens_cmp_kv=None,
    Tensor? seqused_q=None, Tensor? seqused_ori_kv=None, Tensor? seqused_cmp_kv=None,
    Tensor? cmp_residual_kv=None, Tensor? ori_topk_length=None, Tensor? cmp_topk_length=None,
    int? batch_size=None, int? max_seqlen_q=None, int? max_seqlen_ori_kv=None,
    int? max_seqlen_cmp_kv=None, int? ori_topk=None, int? cmp_topk=None, int? cmp_ratio=None,
    int? ori_mask_mode=None, int? cmp_mask_mode=None, int? ori_win_left=None, int? ori_win_right=None, ...)
```

**There is no `metadata_size` parameter.** The op derives its output size from the
die's core counts:

```python
# cann_ops_transformer/ops/attention/sparse_flash_mla/sparse_flash_mla.py
def _get_smla_metadata_size(device):
    cubes, vectors = _get_available_core_counts(device)
    return ((9 * cubes + 8 * vectors + 1023) // 1024) * 1024
```

### Arithmetic on this SKU (950DT-9582)

```
cube_core_num   = 32
vector_core_num = 64
9*32 + 8*64     = 800
((800 + 1023)//1024)*1024 = 1024     <- what the CANN producer returns
hardcoded consumer size  = 2048
```

`output[:2048] = sas_metadata(1024 int32)` is a shape error, not a padded copy:

```
RuntimeError: The expanded size of the tensor (2048) must match the existing size (1024)
at non-singleton dimension 0.  Target sizes: [2048].  Tensor sizes: [1024]
```

### Statement of the bug

This is a **branch bug**: the buffer size is a hardcoded constant where it must be
derived from the producer's actual output. It is **unsatisfiable by construction**
for any die where `9*cubes + 8*vectors <= 1024`. The 2048 constant would hold for a
die with more cores (e.g. 64 cube + 64 vector gives `9*64+8*64 = 1088 -> 2048`);
950DT-9582 with 32/64 simply is not the SKU that assumption fits. We are **not**
claiming to know the author's intent — only that the constant does not fit this SKU.

### Why `attention` and `model` are one defect, not two

`tests/npu/umdk_flash_board.py:237` hardcodes `if raw.shape != (2048,)` against the
same producer. So `attention` fails as a *fixture assumption* and `model` fails as a
*serving-path shape error* — same root cause, different severity. The model failure
is the stronger evidence because it is not a test assumption.

---

## 3. What is NOT the cause (each explicitly ruled out)

- **Not CANN too old.** The image has `9.3.0.P257`, which is what `ascend950_board.md`
  targets (`cann-9.3.0.P257`). `cann_ops_transformer == 1.0.0` is present.
- **Not our build.** The build is provenance-clean (four wheels from the pinned
  commits, `setup rc=0`) and the operator-level numerical check passes at the
  full model geometry: `dsv4-flash` roundtrip at 1, 64 **and 4096** rows, eight
  cards, with zero `RuntimeError`/`Error code` occurrences in `flash-4096.log`.
- **Not the transport.** 8-rank `HcclAllreduce` passes at `world_size=8`, and all
  four `afd_async_*_arch35` operators work in the roundtrip. Income: the plugin's
  private `libafd_umdk_opapi.so` and `custom_transformer` both resolve.
- **Not resource exhaustion or cleanup.** `cleanup.status = "passed"` and
  `shutdown.status = "graceful"` with empty `forced_process_groups` /
  `forced_ffn_processes` in the failing model run.
- **Not a startup/loading failure.** Both servers reached
  `Application startup complete`, loaded the 149 GB FP4 checkpoint, and formed
  8 ranks / 4 EP executors; it dies on the **first inference request**.

---

## 4. Model run evidence (verbatim)

Results dir: `/mnt/xds/sfs/z00952334/v034-results/flash-model.YBF5ZGHH`

```
exit-status.tsv        model   1

run.json (17,013 B, written by the harness):
  acceptance_passed = false
  execution.status  = "failed"
  execution.error   = "Concurrent completions failed:"  + 10 x HTTP 500
  cleanup.status    = "passed"   {"status": "passed"}
  shutdown.status   = "graceful"
                      {"status": "graceful", "forced_process_groups": [],
                       "forced_ffn_processes": [], "forced_log_events": []}
  phases            = 1 entry (name, status, checks, error) — did not complete

evaluation/completions.json   count = 10
  index 0..9   status_code = 500   answer = None   finish_reason = None
```

The case **reached evaluation** (it issued all ten requests) but never reached the
verdict stage, so `verdict.log` is absent.

First real error, from `model.log`:

```
[attention]   File ".../vllm_ascend/attention/dsa_v1.py", line 1777, in _build_sas_metadata
[attention]     output[: self.sas_metadata_buffer_size] = sas_metadata
[attention] RuntimeError: The expanded size of the tensor (2048) must match the existing size (1024)
[attention]   at non-singleton dimension 0.  Target sizes: [2048].  Tensor sizes: [1024]
```

Call chain: `execute_model -> model_states/default.py:619 prepare_attn ->
attn_utils.py:609 build_attn_metadata -> dsa_v1.py:1043 build ->
dsa_v1.py:1801 build_req_metadata -> dsa_v1.py:1913 _build_attention_query ->
dsa_v1.py:1893 build_sas_metadata -> dsa_v1.py:1777 _build_sas_metadata -> FAIL`.
It repeats on every request.

### Parallel with 0.32
The *shape* of this failure matches 0.32 exactly: servers up, ten requests issued,
all ten HTTP 500, graceful cleanup. On 0.32 the cause was the DSA metadata contract;
here it is **the same contract at a different size** (and the inverse direction — on
0.32 a 1024 producer was rejected by a 2048 consumer with `EZ0009`; now the producer
is correct-for-silicon and the consumer's constant is wrong). If a reader meets this
signature again, the DSA metadata contract is the first place to look.

---

## 5. Operational lessons (each cost real time here)

### (a) The recipe strips proxy env → cmake/libcurl stalls silently at 0 bytes
`host_ascend950.sh` forwards only a whitelist of env vars (`AFD_*`, `VLLM_*`,
`DEEPEP_*`, `HCCL_*`) into `docker exec`. `http_proxy` is **not** in it. Setting the
proxy only in `git`/`pip` config is insufficient: vLLM-Ascend's build has cmake fetch
an external dependency, and cmake's `file(DOWNLOAD)` uses libcurl which reads **only**
`http_proxy`/`https_proxy` env vars.

Symptom: `makeself-release-2.5.0-patch1.tar.gz` pinned at **0 bytes**, `setup.log`
frozen, no error message — it presents as an infinite hang. Fix: export
`http_proxy`/`https_proxy` (and `no_proxy=localhost,127.0.0.1,::1,192.168.16.0/24`
so the model's own `127.0.0.1:19280` serving and HCCL traffic are never proxied).

### (b) A passing `hccl-pair` followed by a per-rank `507033` on the group run is our own residue
`hccl-group` failed once with, on rank 5 only:

```
RuntimeError: ExchangeDevice: ... c10_npu::SetDevice(device), error code is 507033
rtSetDevice execution failed, reason=device retain error
```

Cause: our own `/tmp/combine_send_loopback` process from the preceding `attention`
stage still holding a die briefly. **This is the same lesson as 0.32's
`Thread export failed`**: a rank-specific device-acquire failure right after another
stage, with the collective itself proven healthy, is residue/contention — not a
broken transport. Retry on a gate of **3 samples ~10 s apart, PID-identified** (a
single `TOTAL=0` sample can miss a 30-second process).

### (c) `setup.log` is not a liveness signal during the ACLNN phase
`csrc/build_aclnn.sh` writes below `csrc/build/` and does not tee into
`setup.log`. During the kernel compile the log sat unchanged for tens of minutes
while `bisheng` ran at ~99% CPU and the `.o` count rose 266 → 1032. Judge liveness
by build-tree activity (`.o`/`.so` counts, `kernel_meta_*` dirs), not the log.
Related: a long build must be run **detached** (`docker exec -d` + `setsid nohup`,
logging to the persistent mount) because a build held inside a reaped exec session
dies with it.

### (d) `docker save` of a locally-built image needs temp space on the daemon's root
`docker save` writes to `/var/lib/docker/tmp` on the daemon's root filesystem. For
pulled images layers stream; for locally-built 35 GB images it re-tars and needs the
space. Prefer `docker save -o <file on a big filesystem>` then `docker load -i`.

---

## 6. Provenance

```
repo         https://github.com/GuangyuZhu04/afd-plugin
branch       codex/ascend950-umdk-flash-v034
HEAD         b01e6d826f34220a4f1329fc39970aaec0b4cb30

wheels (built in-container from pinned local git mirrors, setup rc=0):
  vllm-0.34.0-cp312-cp312-linux_aarch64.whl                      38,238,677 B
  vllm_ascend-0.1.dev1+g7dcdb690c-cp312-cp312-linux_aarch64.whl   29,157,886 B
  deep_ep-1.0.0+25b5153-cp312-cp312-linux_aarch64.whl              1,993,939 B
  vllm_afd_plugin-0.0.0+gb01e6d8-cp312-cp312-linux_aarch64.whl      1,368,551 B

versions:
  vllm                 0.34.0            (src 62d4bc3c7e33)
  vllm_ascend          0.1.dev1+g7dcdb690c   (src 7dcdb690caf8)
  deep_ep              1.0.0+25b5153
  vllm-afd-plugin      0.0.0+gb01e6d8    (b01e6d82)
  torch                2.10.0+cpu
  torch_npu            2.10.0.post7
  transformers         5.19.0
  triton-ascend        3.6.0.post2
  cann_ops_transformer 1.0.0
  cann_ops_nn          1.0.1
  CANN                 /usr/local/Ascend/cann-9.3.0.P257

container    afd-flash-v034  (docker daemon unix:///var/run/docker-network-lab.sock)
image        127.0.0.1:37404/vllm-ascend-hit90:community-a5-50d1866ba7-c410543d9f
AFD_WORK     /mnt/xds/sfs/data/v034-bringup/work        (-> /work/afd)
checkout     /mnt/xds/sfs/data/v034-bringup/afd-plugin   (-> /workspace/afd-plugin, ro)
model        /mnt/xds/sfs/DeepSeek-V4-Flash               (149 GB, 46 shards, -> /models/DeepSeek-V4-Flash)
HCCL         HCCL_IF_IP=192.168.16.111  HCCL_SOCKET_IFNAME=enp39s0f3
devices      0,1,2,3,4,5,6,7
```

### Results directories (raw evidence)

```
/mnt/xds/sfs/z00952334/v034-results/flash-preflight.aATz3AXk    exit-status: passed 0
/mnt/xds/sfs/z00952334/v034-results/flash-hccl.NvXmKU2n         exit-status: passed 0     <- passing hccl
/mnt/xds/sfs/z00952334/v034-results/flash-hccl.RH77IUHa         exit-status: hccl-group 1 <- 507033 residue run
/mnt/xds/sfs/z00952334/v034-results/flash-roundtrip.hNvVqg33    exit-status: passed 0     <- passing roundtrip
/mnt/xds/sfs/z00952334/v034-results/flash-roundtrip.4DBQC1hk    exit-status: small-65 1   <- tcp connect fail run
/mnt/xds/sfs/z00952334/v034-results/flash-attention.tY9Gdm0o    exit-status: attention 1
/mnt/xds/sfs/z00952334/v034-results/flash-model.YBF5ZGHH        exit-status: model 1
```

Both "failing" runs are retained deliberately: each documents a failure that did
**not** reproduce on a clean gate, and the pair is the evidence for lessons (b)
and the roundtrip retry note.

---

## 7. Reproducing

```bash
export AFD_DOCKER_HOST=unix:///var/run/docker-network-lab.sock
export AFD_CONTAINER=afd-flash-v034
export AFD_WORK=/mnt/xds/sfs/data/v034-bringup/work
export AFD_CHECK_IDLE=0        # recipe's check_idle regex does not match this driver's
                               # 'No process in device.' output; gate manually with
                               # npu-smi info -t proc-mem -i N  (0 'Process id' lines = free)
export HCCL_IF_IP=192.168.16.111
export HCCL_SOCKET_IFNAME=enp39s0f3
recipe=recipe/npu/CAMAsyncAFDConnector/deepseek_v4_flash
bash "$recipe/host_ascend950.sh" preflight
bash "$recipe/host_ascend950.sh" attention
bash "$recipe/host_ascend950.sh" hccl
bash "$recipe/host_ascend950.sh" roundtrip
bash "$recipe/host_ascend950.sh" model
```

Note the recipe bug found in passing: `host_ascend950.sh:80`'s `check_idle` regex does
not match this driver's idle output `"No process in device."`, so it aborts with
`Unrecognized proc-mem output for device 0`. `AFD_CHECK_IDLE=0` is the documented
escape hatch; idle verification was then done manually for every device stage.
