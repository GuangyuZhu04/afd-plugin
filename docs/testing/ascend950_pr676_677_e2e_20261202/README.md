# Upstream PR #676 / #677 end-to-end test on Ascend 950

**Verdict: PR #677 passes end to end.** The full DeepSeek-V4-Flash 4A4F
inference service starts, the standard acceptance passes exactly, and a
supplementary Chinese-output check is clean. #677 contains #676, so this run
covers both.

Tested at `6ba262ac2282b46bb1d8d0644429b4a60131e780` on 2026-12-02, on a
shared Ascend 950 host with eight dies.

## Which commits

```
PR #676 tip  64633c1d8562c2d13a8b483269788a1544bbc34e
PR #677 tip  6ba262ac2282b46bb1d8d0644429b4a60131e780
```

`git merge-base pr676 pr677` returns the #676 tip, so #677 is a descendant of
#676 and testing it exercises both. Verified before the build, not assumed.

Both are based on main at `32ea552`; main has moved on since, and neither PR is
merged at the time of writing.

## Result

| Check | Value |
| --- | --- |
| `exit-status.tsv` | `passed  0` |
| `run.json` `acceptance_passed` | `true` |
| `execution` / `cleanup` | `passed` / `passed` |
| ten answers | `19 20 21 22 23 24 25 26 27 28` |
| `finish_reason` | `stop` on all ten |
| registered ranks | `afd_async: {attention: [0,1,2,3], ffn: [4,5,6,7], mxfp4: [4,5,6,7]}` |

The PR's own verifier agrees when re-run independently against the archived
run:

```
d9dd21fb28a747f694a72799ad673ea1 passed: 4A4F, 10 correct concurrent answers, cleanup passed
VERDICT_RC=0
```

## Chinese output

The service was relaunched with the serve commands recorded in the passing
`run.json` and queried with `chat_template_kwargs: {"thinking": false}`:

```
PROMPT: 请用中文写一句话介绍杭州西湖。
TEXT  : 杭州西湖，以其“欲把西湖比西子，淡妆浓抹总相宜”的诗意风光，被誉为中国江南水乡的璀璨明珠。
U+FFFD: 0    CJK: True

PROMPT: 用中文简单解释一下什么是量子纠缠。
TEXT  : 量子纠缠可以简单理解为：两个粒子之间形成了一种“超距离”的关联……
U+FFFD: 0    CJK: True
```

Fluent Chinese, correct full-width punctuation, no replacement characters.
Full text in `CN-CHECK.md`.

## Build

Built with the PR's own recipe in `source` mode. That is the only mode that
applies `sas_metadata_size.patch`; `wheels` and `installed` reuse a prebuilt
vllm-ascend and would silently drop the DSA fix.

```
vllm-afd-plugin      0.0.0+g6ba262a          <- equals the PR tip
registered_buffers   True
opapi                .../vendors/afd-plugin/op_api/lib/libafd_async_opapi.so
vllm                 0.34.0
vllm-ascend          0.1.dev1+g7dcdb690c
deep_ep              1.0.0+25b5153
torch / torch-npu    2.10.0+cpu / 2.10.0.post7
```

Wall time: vLLM ~7 min, vllm-ascend with native Ascend kernels ~25 min,
DeepEP + plugin ~2 min.

## The SAS metadata patch is in the PR

`recipe/npu/CAMAsyncAFDConnector/deepseek_v4_flash/sas_metadata_size.patch` is
applied by `setup_ascend950.sh` during the build. It fixes the same defect we
found by hand on this board: `dsa_v1.py` sized the SparseFlashMla metadata
buffer with a constant 2048, while the CANN producer derives its length from
the die core counts —
`((9*cubes + 8*vector + 1023)//1024)*1024` = 1024 on this 32-cube/64-vector die.

The PR applies it as a build-time patch to the pinned vllm-ascend, so a run
taken with this recipe is "pinned wheel + PR patch", not pristine `7dcdb690`.

## Environment blockers, neither caused by the PR

**Fresh containers cannot open `/dev/davinci*`.** Every open returned `EBUSY`
in a newly created container while all pre-existing containers worked. Kernel:

```
[ascend] [ERROR] [uda] [uda_occupy_dev_by_ns 1049] Conflict open udevid.
```

The knock-on failure is subtle: `import torch` then could not read the console
log level and printed five lines to stdout, which corrupted CMake's
`CMAKE_PREFIX_PATH` and made `find_package(Torch)` fail, so the vllm-ascend
build died with a misleading CMake error. Only `--privileged` containers could
open the devices, so the build and run happened in one. This is host/driver
state, not a PR defect.

`/dev/devmm_svm` is also absent on this host, so device lists mentioning it must
be adjusted.

**`gcc-toolset-14` is not in a fresh container**, which fails DeepEP's C++20
`<format>` probe. The recipe installs it itself with `AFD_INSTALL_BUILD_DEPS=1`.

## Shared-card etiquette

Every device stage was gated on all eight dies free for three consecutive
samples ~10 s apart, reading `npu-smi info -t proc-mem` rather than the summary
table. Die 0 was held for about 45 minutes by another tenant; the run waited
instead of evicting. `gate.log` records the pass after 97 samples, and all eight
dies were released afterwards.

## Shutdown note

`shutdown.status` is `forced`: two Attention processes were force-killed at
teardown. `cleanup` still reports `passed`, the dies were released, and the PR's
own board document records the same behaviour for the reference fork. Recorded
for accuracy, not counted as a defect.

## Files

```text
PR677-REPORT.md         the full report for this run
CN-CHECK.md             Chinese prompts, answers and encoding check
run.json                verdict, deployment, per-phase result
completions.json        the ten requests with answers and timings
afd_async-runtime.json  package versions and source commits
exit-status.tsv         passed<TAB>0
gate.log                the eight-die idle gate timeline
manifest.txt            run manifest
```

Raw logs for this run are at
`/mnt/xds/sfs/z00952334/v034-results/pr677/` on the test host.

## Scope

This shows the two PRs start the service and answer correctly for the ten
standard prompts plus two Chinese prompts. It measures no throughput and no
accuracy beyond those prompts.
