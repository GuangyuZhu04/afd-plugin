#!/bin/bash
# Ask the verified async-CAM deployment Chinese questions.
#
# The deployment that works is the one the pytest case drives: it starts
# attention and ffn as one coordinated unit. Hand-rolling the two services
# produced HCCL rank conflicts, and patching from pytest did not reach the
# runner because the harness launches it as a separate process. So this runs
# the same case against an extracted copy whose prompt and answer check were
# rewritten to Chinese; the repository is untouched.
set -uo pipefail
W=${AFD_WORK:-/home/z00952334/A3_AFD/work/afd-umdk-e2e}
export DOCKER_HOST=unix:///var/run/docker-network-lab.sock
NAME=$(cat "$W/.container-name")
RUN=$W/runs/chinese-$(date +%m%d%H%M%S)
mkdir -p "$RUN"
CRUN=/work/runs/$(basename "$RUN")
echo "run dir: $RUN"

cp /tmp/rewrite2.py "$W/probes/rewrite_chinese.py"

ENVX=$(cat <<'EOS'
  source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
  [ -f /work/artifacts/stack-env.sh ] && . /work/artifacts/stack-env.sh
  SP=/usr/local/python3.12.16/lib/python3.12/site-packages
  A=$SP/afd_plugin/_cann_ops_custom/vendors/afd-plugin
  V=/mnt/xds/sfs/_cann_ops_custom_copy/vendors/custom_transformer
  export ASCEND_CUSTOM_OPP_PATH="$A:$V"
  export LD_LIBRARY_PATH="$A/op_api/lib:$V/op_api/lib:${LD_LIBRARY_PATH:-}"
  export AFD_CUST_OPAPI_LIB_PATH="$A/op_api/lib/libafd_umdk_opapi.so"
  export SOC_VERSION=950 HCCL_OP_EXPANSION_MODE=AIV
  export HCCL_CONNECT_TIMEOUT=3600 HCCL_EXEC_TIMEOUT=2000
  export HCCL_IF_IP=192.168.16.111 HCCL_SOCKET_IFNAME=enp39s0f3
  export ASCEND_PROCESS_LOG_PATH=/work/RUNDIR/plog
  export ASCEND_WORK_PATH=/work/RUNDIR
  export AFD_E2E_BACKEND=npu
  export AFD_E2E_DEVICES=0,1,2,3,4,5,6,7
  export AFD_NPU_E2E_MODEL=/mnt/xds/sfs/DeepSeek-V4-Flash
  export AFD_NPU_E2E_VLLM_BIN=/usr/local/python3.12.16/bin/vllm
  export AFD_NPU_DSV4_E2E_API_PORT=19280
  export AFD_NPU_DSV4_E2E_AFD_PORT=6455
  export AFD_NPU_E2E_STARTUP_TIMEOUT=2400
EOS
)
ENVX=${ENVX//\/work\/RUNDIR/$CRUN}
mkdir -p "$RUN/plog"

# The container command is built as one string so the shell that runs it is
# the container shell: $$ and TS must expand there, not here.
CMD="$ENVX; \
  TS=/tmp/chin-\$\$; rm -rf \$TS; mkdir -p \$TS; \
  git -C /work/src/afd-plugin archive HEAD tests | tar -x -C \$TS; \
  python3 /work/probes/rewrite_chinese.py \$TS || exit 9; \
  cd \$TS; \
  timeout 2400 python3 -m pytest -q -s --basetemp $CRUN/pytest \
    \"tests/e2e/models/deepseek_v4_flash/test_async_cam_npu.py::test_deepseek_v4_flash_async_cam[afd-dsv4-flash-async-cam-dp2tp2-ep4]\" \
    > $CRUN/e2e.log 2>&1; echo exit=\$?"

docker exec "$NAME" bash -lc "$CMD"
rc=$?

echo "=== requests and answers ==="
grep -aE "^Request [0-9]+:|Concurrent completions|wrong answer" "$RUN/e2e.log" 2>/dev/null | tail -20
echo
echo "=== case verdict ==="
grep -aE "E2E CASE" "$RUN/e2e.log" 2>/dev/null | tail -2
echo
echo "run dir: $RUN"
exit $rc
