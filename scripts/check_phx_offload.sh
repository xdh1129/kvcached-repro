#!/bin/bash
# Phoenix SSD-direct KV offload check on GPU 7: loads phoenixfs + member ACLs, runs
# check_lmcache.sh (CONNECTOR=ssddirect SSD_STORE=phoenix), then restores both.
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
LOADED=0
restore() {
    if ((LOADED)); then
        grep -q '^phoenixfs ' /proc/modules && sudo rmmod phoenixfs
        sudo setfacl -x u:poc /dev/nvme1n1 /dev/nvme2n1
        echo "restored: phoenixfs unloaded, ACLs removed"
    fi
}
trap restore EXIT
grep -q "^phoenixfs " /proc/modules || { make -C /home/poc/xdh/phoenix-eval/phoenix/build/module refresh-pat-snapshot && sudo insmod /home/poc/xdh/phoenix-eval/phoenix/build/module/phoenixfs.ko phxfs_numa_node=1 phxfs_map_mode=1 || exit 1; }
LOADED=1
sudo setfacl -m u:poc:r /dev/nvme1n1 /dev/nvme2n1 || exit 1
export TIERED_PHX_LIB=/home/poc/xdh/phoenix-eval/phoenix/build_t16/libphoenix.so
for dt in auto fp8; do
    GPU=7 PORT=31311 CHECK_TAG=ssd_phx_$dt CONNECTOR=ssddirect SSD_STORE=phoenix TOKENS=8192 KV_DTYPE=$dt \
        bash "$ROOT/scripts/check_lmcache.sh"
done
