"""Write <run_dir>/instance_args.tsv: the prefix-KV offload config (vLLM OffloadingConnector)
of every instance for one offload path (AgentX round 2).

  dram+dram, meet+phoenix  CPU tier (DRAM) of CPU_GIB[role]
  dram+ssd                 tiered_restore.kv_offload_ssd with ssd_store "ssd": GPU <-> SSD slab through
                           a per-thread pinned bounce buffer (POSIX O_DIRECT, both directions)
  dram+phoenix             tiered_restore.kv_offload_ssd: GPU <-> SSD slab, GDS write, Phoenix read
  Both SSD paths: SSD_GIB[role] per instance, same scheduler-side manager; they differ only in I/O.
  (dram+ssd used vLLM's TieringOffloadingSpec until 2026-11-30: its 16 GiB CPU tier promoted
  prefixes at lookup and evicted them before use, so 66-82% of SSD reads were re-reads.)
Roles follow the instance index: a1 = L, a2 = M, a3 = S.
usage: python agentx2_instance_args.py <run_dir> <path> <kvoff root>
"""
import json
import os
import sys

CPU_GIB = {"L": 48, "M": 24, "S": 16}
SSD_GIB = {"L": 64, "M": 32, "S": 16}
ROLE = {"1": "L", "2": "M", "3": "S"}


def config(path, role, root, name):
    if path in ("dram+dram", "meet+phoenix"):
        extra = {"cpu_bytes_to_use": CPU_GIB[role] << 30}
    elif path in ("dram+ssd", "dram+phoenix"):
        d = os.path.join(root, name)
        extra = {"spec_name": "SsdDirectOffloadingSpec", "spec_module_path": "tiered_restore.kv_offload_ssd",
                 "ssd_dir": d, "ssd_bytes_to_use": SSD_GIB[role] << 30,
                 "ssd_store": "ssd" if path == "dram+ssd" else "phoenix"}
    else:
        raise SystemExit(f"unknown offload path {path}")
    cfg = {"kv_connector": "OffloadingConnector", "kv_role": "kv_both", "kv_connector_extra_config": extra}
    return "--kv-transfer-config " + json.dumps(cfg, separators=(",", ":"))


def main():
    run_dir, path, root = sys.argv[1:4]
    with open(os.path.join(run_dir, "instance_args.tsv"), "w") as out:
        for line in open(os.path.join(run_dir, "instances.tsv")):
            name = line.split("\t")[0]
            role = ROLE[name.rsplit("_a", 1)[1]]
            out.write(f"{name}\t{config(path, role, root, name)}\n")
    print(open(os.path.join(run_dir, "instance_args.tsv")).read(), end="")


if __name__ == "__main__":
    main()
