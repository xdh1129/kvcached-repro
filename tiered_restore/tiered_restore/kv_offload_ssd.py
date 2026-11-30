"""GPU <-> SSD direct prefix-KV offload for vLLM's OffloadingConnector (dram+phoenix path).

vLLM's built-in tiers stage every SSD transfer through a CPU tier. This spec has no CPU
tier: offloaded blocks live in one slab file per instance on /mnt/raid0, written from GPU
memory with GDS (cuFile through md0) and read back into GPU memory with Phoenix P2P from
the RAID0 member NVMes (tiered_restore.phoenix.PhoenixStore), or with GDS (store="gds"), or
with POSIX O_DIRECT through a pinned host bounce buffer in both directions (store="ssd",
the dram+ssd path).

Use:
  --kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both",
    "kv_connector_extra_config":{"spec_name":"SsdDirectOffloadingSpec",
      "spec_module_path":"tiered_restore.kv_offload_ssd",
      "ssd_dir":"/mnt/raid0/xdh/kvoff/<instance>","ssd_bytes_to_use":<bytes>,
      "ssd_store":"phoenix"|"gds"|"ssd"}}'

Scheduler side: vLLM's CPUOffloadingManager (LRU over slot ids); a slot is a slab offset.
Worker side: SsdDirectOffloadingWorker turns (GPU block id, slot id) pairs into
(gpu_ptr, nbytes, file offset) regions and runs them on a background thread per direction.

Restrictions (checked at start): one KV cache group, blocks_per_chunk == 1.
Logs each finished job to TIERED_KVOFF_LOG (JSON lines: t_start, t_end, dir, bytes, regions)
when that is set.
"""

import json
import os
import queue
import threading
import time

import torch
from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadingManager,
    OffloadingSpec,
    OffloadingWorker,
    TransferResult,
)
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager

logger = init_logger("vllm.tiered_restore.kv_offload_ssd")
ALIGN = 4096
KIND = "kvoff"


def _round_up(x, a):
    return (x + a - 1) // a * a


class SsdDirectOffloadingSpec(OffloadingSpec):
    @classmethod
    def build_metric_definitions(cls, extra_config):
        # the scheduler side is CPUOffloadingManager, which reports the CPU spec's metrics
        from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
        return CPUOffloadingSpec.build_metric_definitions(extra_config)

    def __init__(self, config):
        super().__init__(config)
        ex = self.extra_config
        self.ssd_dir = ex["ssd_dir"]
        self.store_name = ex.get("ssd_store", "phoenix")
        if self.blocks_per_chunk != 1:
            raise ValueError(f"SsdDirectOffloadingSpec needs blocks_per_chunk == 1, got {self.blocks_per_chunk}")
        if config.worker_kv_bytes_per_block <= 0 or config.parallel.world_size != 1:
            raise ValueError("SsdDirectOffloadingSpec supports one worker (TP=1) only")
        self.slot_bytes = _round_up(config.worker_kv_bytes_per_block, ALIGN)
        self.num_chunks = int(ex["ssd_bytes_to_use"]) // self.slot_bytes
        self._manager = None
        self._worker = None

    def get_manager(self) -> OffloadingManager:
        if self._manager is None:
            self._manager = CPUOffloadingManager(
                num_chunks=self.num_chunks,
                cache_policy=self.extra_config.get("eviction_policy", "lru"),
                enable_events=self.kv_events_config.enable_kv_cache_events,
                store_threshold=int(self.extra_config.get("store_threshold", 0)),
            )
        return self._manager

    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if self._worker is None:
            self._worker = SsdDirectOffloadingWorker(kv_caches, self.slot_bytes, self.num_chunks,
                                                     self.ssd_dir, self.store_name)
        return self._worker


class SsdDirectOffloadingWorker(OffloadingWorker):
    def __init__(self, kv_caches, slot_bytes, num_slots, ssd_dir, store_name):
        if len(kv_caches.group_data_refs) != 1:
            raise ValueError("SsdDirectOffloadingWorker supports one KV cache group only")
        # per canonical tensor: base pointer, row stride (bytes), page bytes, offset inside a slot
        self.tensors = []
        off = 0
        for t in kv_caches.tensors:
            ten = t.tensor
            stride = ten.stride(0) * ten.element_size()
            self.tensors.append((ten.data_ptr(), stride, t.page_size_bytes, off))
            off += t.page_size_bytes
        if off > slot_bytes:
            raise ValueError(f"pages of one block ({off} B) exceed the slot ({slot_bytes} B)")
        self.slot_bytes, self.num_slots = slot_bytes, num_slots
        # one region per block when every tensor is a block-interleaved view of one span
        # (kvcached's contiguous layout): [min base, min base + stride) holds all pages
        bases = sorted(self.tensors)
        self.coalesced = (len({s for _, s, _, _ in self.tensors}) == 1 and
                          all(b2[0] - b1[0] == b1[2] for b1, b2 in zip(bases, bases[1:])) and
                          bases[-1][0] + bases[-1][2] - bases[0][0] == bases[0][1] and
                          [t[3] for t in bases] == [t[3] for t in sorted(self.tensors, key=lambda x: x[3])])
        self.device = torch.cuda.current_device()
        from .stores import make_store
        os.makedirs(ssd_dir, exist_ok=True)
        self.store = make_store(store_name, self.device, ssd_dir, threads=8, chunk_mb=64)
        path = os.path.join(ssd_dir, f"{KIND}.bin")
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            os.posix_fallocate(fd, 0, num_slots * slot_bytes)
        finally:
            os.close(fd)
        self.log = os.environ.get("TIERED_KVOFF_LOG")
        self.done = queue.Queue()
        self.pending = {}  # job id -> threading.Event
        self.q = {"store": queue.Queue(), "load": queue.Queue()}
        self.threads = [threading.Thread(target=self._loop, args=(d,), daemon=True,
                                         name=f"kvoff-{d}") for d in ("store", "load")]
        for th in self.threads:
            th.start()
        logger.info("SSD KV offload (%s): %d slots x %d B in %s, %d tensors, coalesced=%s",
                    store_name, num_slots, slot_bytes, ssd_dir, len(self.tensors), self.coalesced)

    def _regions(self, gpu_blocks, slots):
        regs = []
        if self.coalesced:
            base, stride = min(self.tensors)[0], self.tensors[0][1]
            pairs = sorted(zip(gpu_blocks, slots), key=lambda p: p[1])
            for b, s in pairs:  # merge runs where both the GPU block and the slot advance by one
                ptr, foff = base + int(b) * stride, int(s) * self.slot_bytes
                if regs and regs[-1][0] + regs[-1][1] == ptr and regs[-1][2] + regs[-1][1] == foff \
                        and stride == self.slot_bytes:
                    regs[-1] = (regs[-1][0], regs[-1][1] + stride, regs[-1][2])
                else:
                    regs.append((ptr, stride, foff))
        else:
            for b, s in zip(gpu_blocks, slots):
                for base, stride, page, toff in self.tensors:
                    regs.append((base + int(b) * stride, page, int(s) * self.slot_bytes + toff))
        return regs

    def _submit(self, direction, job_id, gpu_spec, slot_spec):
        gpu_blocks = list(gpu_spec.block_ids)
        slots = list(slot_spec.block_ids)
        if len(gpu_blocks) != len(slots):
            raise ValueError(f"{direction}: {len(gpu_blocks)} GPU blocks vs {len(slots)} slots")
        ev = None
        if direction == "store":  # the KV is written by kernels still in flight on the compute stream
            ev = torch.cuda.Event()
            ev.record()
        self.pending[job_id] = threading.Event()
        self.q[direction].put((job_id, gpu_blocks, slots, ev))
        return True

    def submit_store(self, job_id: int, src_spec: GPULoadStoreSpec, dst_spec: LoadStoreSpec) -> bool:
        return self._submit("store", job_id, src_spec, dst_spec)

    def submit_load(self, job_id: int, src_spec: LoadStoreSpec, dst_spec: GPULoadStoreSpec) -> bool:
        return self._submit("load", job_id, dst_spec, src_spec)

    def _load(self, job_id, regs):
        """Phoenix opens a session per load and registers a fresh GPU staging pool; under heavy
        swapping the GPU memory can be too fragmented for the kernel's contiguous BAR remap
        (phxfs_open fails with -EINVAL). Retry once, then read the same file through GDS
        (PhoenixStore is a GdsStore), so a failed open costs speed, not the engine."""
        if self.store.name != "phoenix":
            return self.store.load(KIND, regs), self.store.name
        for attempt in range(2):
            try:
                return self.store.load(KIND, regs), "phoenix"
            except RuntimeError as e:
                if "phxfs_open" not in str(e):
                    raise
                logger.warning("SSD KV offload load job %d: %s (attempt %d)", job_id, e, attempt + 1)
                time.sleep(0.05)
        from .stores import GdsStore
        return GdsStore.load(self.store, KIND, regs), "gds-fallback"

    def _loop(self, direction):
        torch.cuda.set_device(self.device)
        while True:
            item = self.q[direction].get()
            if item is None:
                return
            job_id, gpu_blocks, slots, ev = item
            t0 = time.time()
            ok, nbytes, nregs, via = True, 0, 0, self.store.name
            try:
                if ev is not None:
                    ev.synchronize()
                regs = self._regions(gpu_blocks, slots)
                nregs = len(regs)
                if direction == "store":
                    st = self.store.save(KIND, regs)
                else:
                    st, via = self._load(job_id, regs)
                nbytes = st.get("bytes", 0)
            except Exception:
                logger.exception("SSD KV offload %s job %d failed", direction, job_id)
                ok = False
            t1 = time.time()
            if self.log:
                with open(self.log, "a") as f:
                    f.write(json.dumps({"t_start": t0, "t_end": t1, "dir": direction, "job": job_id,
                                        "blocks": len(gpu_blocks), "regions": nregs, "bytes": nbytes,
                                        "ok": ok, "store": via}) + "\n")
            self.done.put(TransferResult(job_id=job_id, success=ok, transfer_size=nbytes,
                                         transfer_time=t1 - t0))
            self.pending.pop(job_id).set()

    def get_finished(self) -> list[TransferResult]:
        out = []
        while True:
            try:
                out.append(self.done.get_nowait())
            except queue.Empty:
                return out

    def wait(self, job_ids: set[int]) -> None:
        for j in list(job_ids):
            ev = self.pending.get(j)
            if ev is not None:
                ev.wait()

    def shutdown(self) -> None:
        for d in ("store", "load"):
            self.q[d].put(None)
        for th in self.threads:
            th.join(timeout=30)
