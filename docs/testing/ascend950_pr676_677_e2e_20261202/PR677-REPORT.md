# PR #677 (contains #676) end-to-end test on Ascend 950 — PASSED

**Verdict: PR #677 works end to end on the Ascend 950 board.** It builds from the
PR's own recipe in `source` mode, the full DeepSeek-V4-Flash 4A4F inference
service starts, and the standard acceptance passes exactly: ten concurrent
requests answered 19..28 with `finish_reason=stop`, `acceptance_passed: true`,
`cleanup: passed`. A supplementary Chinese-output check also passes with no
mojibake.

Date: 2026-12-02 · Host: shared Ascend 950, dies 0-7 · Tested PR: `6ba262ac2282b46bb1d8d0644429b4a60131e780`

---

## 1. Which PR was tested

```
$ git merge-base pr676 pr677
64633c1d8562c2d13a8b483269788a1544bbc34e     # == pr676 tip
$ git merge-base --is-ancestor pr676 pr677 && echo YES
YES pr676 is ancestor of pr677
$ git rev-parse pr677
6ba262ac2282b46bb1d8d0644429b4a60131e780
```

Confirmed: **#677 contains #676**, so testing #677 alone covers both. Both tips
match the values in the task brief exactly.

## 2. Build — PASSED

The PR was built with its own recipe in `source` mode, which is the only mode
that applies `sas_metadata_size.patch` (`wheels`/`installed` reuse a prebuilt
vllm-ascend and would silently omit the DSA fix). The plugin wheel was built
with the PR's required Ascend operator flags.

```
$ head -1 <work>/build.QGA1rcks/setup.log
=== PR677 SETUP RC=0 ...

$ sha256sum wheels/*/*.whl
c26db8d5...  deep_ep-1.0.0+25b5153-cp312-cp312-linux_aarch64.whl
ffd7fbb9...  vllm_ascend-0.1.dev1+g7dcdb690c.d20261202-cp312-cp312-linux_aarch64.whl
26140a59...  vllm-0.34.0-cp312-cp312-linux_aarch64.whl
f7a52cdd...  vllm_afd_plugin-0.0.0+g6ba262a-cp312-cp312-linux_aarch64.whl
```

Installed stack verified from a neutral cwd:

```
plugin: 0.0.0+g6ba262a                  <- equals PR677 tip
registered_buffers: True                <- 950 registered-buffer transport present
opapi: .../afd_plugin/_cann_ops_custom/vendors/afd-plugin/op_api/lib/libafd_async_opapi.so (is_file=True)
vllm: 0.34.0 · vllm-ascend: 0.1.dev1+g7dcdb690c · torch 2.10.0+cpu · torch-npu 2.10.0.post7
deep_ep AFDBuffer: True
```

The PR's SAS backport applied cleanly to the pinned vllm-ascend commit:

```
$ git apply --check sas_metadata_size.patch   # rc=0
$ git apply sas_metadata_size.patch && echo APPLIED OK
APPLIED OK
$ grep -c _smla_metadata_size vllm_ascend/attention/dsa_v1.py
3
```

Build wall time on this host: vLLM ~7 min, vllm-ascend (with native Ascend
kernels) ~25 min, DeepEP + plugin ~2 min.

## 3. Acceptance — PASSED

Run dir: `/mnt/xds/sfs/z00952334/v034-results/flash-model.anfnG7yf`
(run_id `d9dd21fb28a747f694a72799ad673ea1`)

| Required check | Result |
| --- | --- |
| `exit-status.tsv` = `passed<TAB>0` | **passed 0** |
| `run.json` `acceptance_passed` | **true** |
| ten requests answer exactly 19..28 | **exact** |
| `finish_reason=stop` on all ten | **stop x10** |
| `cleanup.status` | **passed** |

```
$ cat exit-status.tsv | cat -A
passed^I0$

$ jq '{case_id, execution, cleanup, acceptance_passed}' run.json
case_id: afd-dsv4-flash-async-cam-dp2tp2-ep4
execution: {'status': 'passed'}
cleanup:   {'status': 'passed'}
acceptance_passed: True
evaluation.result: {"request_count": 10, "answer_checked": true,
  "afd_async": {"attention": [0,1,2,3], "ffn": [4,5,6,7], "mxfp4": [4,5,6,7]}}
```

The ten answers, from `evaluation/completions.json`:

```
idx code    content  finish
  0  200         19  stop
  1  200         20  stop
  2  200         21  stop
  3  200         22  stop
  4  200         23  stop
  5  200         24  stop
  6  200         25  stop
  7  200         26  stop
  8  200         27  stop
  9  200         28  stop
```

Provenance recorded in `afd_async-runtime.json`:

```
source_commits: vllm 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
                vllm-ascend 7dcdb690caf879a17ab07382880d5773f5202e20
packages: vllm-afd-plugin 0.0.0+g6ba262a
```

The PR's own verifier was re-run independently against the archived run and
agreed:

```
$ python -m tests.npu.afd_async_model_verdict <run-dir> --wheel-commit 6ba262a...
d9dd21fb28a747f694a72799ad673ea1 passed: 4A4F, 10 correct concurrent answers, cleanup passed
VERDICT_RC=0
```

### Shutdown note (not a failure)

`shutdown.status` is `forced` with two Attention processes force-killed at
teardown. This is the same behaviour the PR's own board doc records for the
reference fork ("six forcibly terminated Attention processes"), `cleanup`
still reports `passed`, and the verdict tool accepts it. Recorded for accuracy,
not counted as a defect.

## 4. Chinese-output check — PASSED (supplementary)

The service was relaunched with the exact serve commands recorded in the passing
`run.json` and queried with `/v1/chat/completions`
(`chat_template_kwargs: {"thinking": false}`).

```
PROMPT: 请用中文写一句话介绍杭州西湖。
STATUS: 200 FINISH: stop
TEXT: 杭州西湖，以其“欲把西湖比西子，淡妆浓抹总相宜”的诗意风光，被誉为中国江南水乡的璀璨明珠。
REPLACEMENT_CHARS: 0   HAS_CJK: True

PROMPT: 用中文简单解释一下什么是量子纠缠。
STATUS: 200 FINISH: stop
TEXT: 量子纠缠可以简单理解为：两个粒子之间形成了一种“超距离”的关联，无论它们相隔多远，
只要其中一个粒子的状态发生变化，另一个粒子会瞬间“感知”并做出相应的改变。……
REPLACEMENT_CHARS: 0   HAS_CJK: True
```

Fluent Chinese, correct punctuation, zero U+FFFD. Full text in `CN-CHECK.md`.

## 5. Environment blockers hit (both resolved, neither caused by the PR)

### 5a. New containers cannot open /dev/davinci* — host/driver state, worked around

My first attempt created a fresh container from the PR's own
`container_ascend950.sh`. In that container **every** `/dev/davinci*` open
failed with `EBUSY` (errno 16), including in a brand-new container created with
byte-identical device/bind config to the known-good one, while all pre-existing
containers opened them fine. The kernel logged:

```
[ascend] [ERROR] [uda] [uda_occupy_dev_by_ns 1049] Conflict open udevid.
         (udevid=0; access_ns=0000000000000000; ns=0000000000000000)
```

Consequence: `import torch` could not read the console log level and printed
five lines to **stdout**, which corrupted CMake's `append_cmake_prefix_path`
and made the vllm-ascend build fail with:

```
CMake Error at CMakeLists.txt:20 (find_package):
  Could not find a package configuration file provided by "Torch" ...
ERROR: Failed building wheel for vllm_ascend
```

Only `--privileged` containers could open the devices. I therefore built and ran
inside a **privileged** container (`afd-flash-pr677b`) created with the same
devices, binds, image and env as the working container, rather than touching any
other tenant. This is an environment/driver condition, **not** a PR defect.

### 5b. gcc-toolset-14 absent in a fresh container

DeepEP's C++20 probe needs `<format>` and elfutils, which the base image lacks
(`fatal error: format: No such file or directory`). Fixed by
`dnf install gcc-toolset-14-{gcc-c++,libstdc++-devel,libgcc} elfutils-devel
elfutils-libelf-devel` through the site proxy. The PR's recipe already handles
this itself with `AFD_INSTALL_BUILD_DEPS=1`; I had disabled it because that path
had already been exercised. Again environment setup, not a PR issue.

### Shared-card etiquette

Every device-touching stage was gated on all 8 dies free for **three
consecutive samples ~10 s apart**. Die 0 was held for ~45 min by another
tenant's `tent_ascend_direct_smoke` (container `tuo17`); I waited rather than
evicting. Gate timeline in `gate.log`; `GATE_PASS` at 12:32:31 after 97 ticks.
All my orphaned engine workers were killed afterwards and all 8 dies verified
released (`0 0 0 0 0 0 0 0`).

## 6. Reproduce

```bash
# container
docker --context network_lab exec -d afd-flash-pr677b bash /work/afd/run-setup.sh   # sourced recipe, mode=source
# acceptance (gated)
bash /mnt/xds/sfs/data/v034-bringup/work/pr677/gate-and-model.sh
```

## 7. Exact paths

| Item | Path |
| --- | --- |
| PR clone (host) | `/mnt/xds/sfs/z00952334/afd-plugin-pr677` @ `6ba262a` |
| Container | `afd-flash-pr677b` (privileged, image `...community-a5-50d1866ba7-c410543d9f`) |
| Build/work dir | `/mnt/xds/sfs/data/v034-bringup/work/pr677` (container `/work/afd`) |
| venv | `.../work/pr677/build.QGA1rcks/venv` |
| stack-env | `.../work/pr677/build.QGA1rcks/stack-env.sh` |
| Acceptance results | `/mnt/xds/sfs/z00952334/v034-results/flash-model.anfnG7yf` |
| Evidence copies | `/mnt/xds/sfs/z00952334/v034-results/pr677/` |
| Build log | `/mnt/xds/sfs/z00952334/v034-results/pr677/setup.log` |

The old repo `/mnt/xds/sfs/data/v034-bringup/afd-plugin` was not modified, and
no PR source was patched to make tests pass.
