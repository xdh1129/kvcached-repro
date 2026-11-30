"""vLLM plugin: tiered sleep/wake for multi-LLM agent restore.

Loaded in every vLLM process through the ``vllm.general_plugins`` entry point.
It registers the ``tiered`` sleep-mode backend (backend.py). When TIERED_WEIGHTS
is set, it also does three things:

1. Selects ``tiered`` in place of the default ``cumem`` backend. vLLM 0.30
   has no CLI flag for ``sleep_mode_backend``.
2. Keeps the KV of paused requests (unless TIERED_KV=recompute). ``sleep(level=1, mode="keep")`` normally
   resets the prefix cache with ``reset_running_requests=True``, which preempts
   the frozen requests and throws their KV away. Under PAUSED_ALL ("keep") the
   cache reset is now skipped, so the requests resume on the restored KV.
3. Records the virtual KV tensors that kvcached creates, so the backend can
   find the bytes behind each in-use kvcached page.

Configuration (environment):
  TIERED_WEIGHTS   dram | ssd | gds   where weights go on sleep
  TIERED_KV        dram | ssd | gds   where in-use KV pages go on sleep;
                   recompute: KV is not kept (RECOMPUTE preemption): vLLM's
                   cache reset preempts the frozen requests, which re-prefill on wake
  TIERED_PARALLEL  1 (default) loads weights and KV concurrently on wake; 0 loads
                   weights first, then KV
  TIERED_DIR       directory for ssd/gds files (one per instance)
  TIERED_LOG       JSON-lines file, one line per suspend/resume
  TIERED_KEEP_CONNECTOR_CACHE=1   a sleep clears the GPU prefix cache but not the KV connector's
                   store (LMCache): woken instances load their prefixes back from it
  TIERED_IO_THREADS, TIERED_CHUNK_MB   I/O parallelism and chunk size (8, 64)
  TIERED_GDS_CHUNK_MB   GDS chunk size, registered per I/O (256)

Defaults follow vLLM's sleep mode (weights saved every sleep, host buffers pinned
per sleep). Optimizations of our own, all off by default (see backend.py, stores.py):
  TIERED_WEIGHTS_SAVE=once        save the static weights once
  TIERED_KV_MERGE=1               merge consecutive KV pages into larger I/Os
  TIERED_WEIGHTS_PACE=1           pace DRAM weights during a wake with GDS KV
  TIERED_DRAM_KV_RESERVE_GB=<n>   keep a pinned DRAM KV buffer of n GB
  TIERED_GDS_GATE=1               one process at a time does GDS I/O
  TIERED_GDS_STAGE_MB=<n>         GDS I/O in n MiB spans through registered GPU staging buffers
"""

import os

_PATCHED = "_tiered_restore_patched"


def register() -> None:
    from vllm.device_allocator.sleep_mode_backend import SleepModeBackendFactory

    if "tiered" not in SleepModeBackendFactory._registry:
        SleepModeBackendFactory.register_backend("tiered", "tiered_restore.backend", "TieredBackend")
    if os.environ.get("TIERED_REQ_LOG") and not getattr(SleepModeBackendFactory, _PATCHED + "_req", False):
        setattr(SleepModeBackendFactory, _PATCHED + "_req", True)
        _log_request_stats(os.environ["TIERED_REQ_LOG"])
    if os.environ.get("TIERED_KVXFER_LOG") and not getattr(SleepModeBackendFactory, _PATCHED + "_xfer", False):
        setattr(SleepModeBackendFactory, _PATCHED + "_xfer", True)
        _log_kv_transfers(os.environ["TIERED_KVXFER_LOG"])
    if os.environ.get("TIERED_KVOFF_LOG") and not getattr(SleepModeBackendFactory, _PATCHED + "_fs", False):
        setattr(SleepModeBackendFactory, _PATCHED + "_fs", True)
        _log_fs_tier(os.environ["TIERED_KVOFF_LOG"])
    if not os.environ.get("TIERED_WEIGHTS") or getattr(SleepModeBackendFactory, _PATCHED, False):
        return
    setattr(SleepModeBackendFactory, _PATCHED, True)
    _select_tiered_backend(SleepModeBackendFactory)
    if os.environ.get("TIERED_KV") != "recompute":
        _keep_kv_on_keep_pause()
    if os.environ.get("TIERED_KEEP_CONNECTOR_CACHE") == "1":
        _keep_connector_cache_on_pause()
    _record_kvcached_tensors()


def _select_tiered_backend(factory) -> None:
    from vllm.logger import init_logger

    logger = init_logger("vllm.tiered_restore")

    def create_backend(cls, model_config):
        logger.info("Using sleep-mode backend: tiered (weights=%s, kv=%s, parallel=%s)",
                    os.environ["TIERED_WEIGHTS"], os.environ.get("TIERED_KV", "dram"),
                    os.environ.get("TIERED_PARALLEL", "1"))
        return cls.get_backend_class("tiered")()

    factory.create_backend = classmethod(create_backend)


def _keep_kv_on_keep_pause() -> None:
    from vllm.v1.core.sched.interface import PauseState
    from vllm.v1.engine.core import EngineCore

    finish_pause = EngineCore._finish_pause

    def _finish_pause(self, clear_cache: bool) -> None:
        if self.scheduler.pause_state == PauseState.PAUSED_ALL:
            clear_cache = False
        finish_pause(self, clear_cache)

    EngineCore._finish_pause = _finish_pause


def _keep_connector_cache_on_pause() -> None:
    """A sleep resets the GPU prefix cache but leaves the KV connector's store (LMCache) alone.

    vLLM 0.30 clears caches on a level>=1 pause with reset_connector=True, which also wipes
    every object in the LMCache server, so a woken instance can never load its prefix back.
    """
    from vllm.v1.engine.core import EngineCore

    reset_caches = EngineCore._reset_caches

    def _reset_caches(self, reset_running_requests: bool = True, reset_connector: bool = True) -> None:
        _drop_finished_loads(self.scheduler)
        sched = self.scheduler
        if not getattr(sched, "defer_block_free", False):
            reset_caches(self, reset_running_requests=reset_running_requests, reset_connector=False)
            return
        # Async scheduling defers a freed request's blocks until the step that may still write
        # them is processed; the preemptions inside the reset would park the running requests'
        # blocks there and the reset would see them as used. The pause finishes only from the
        # idle callback, i.e. with an empty batch queue: no step is in flight, so free now.
        if self.batch_queue:
            raise RuntimeError("sleep reset with a batch still in flight")
        sched.defer_block_free = False
        try:
            while sched.deferred_frees:
                _, blocks = sched.deferred_frees.popleft()
                sched.kv_cache_manager.block_pool.free_blocks(reversed(blocks))
            try:
                reset_caches(self, reset_running_requests=reset_running_requests, reset_connector=False)
            except RuntimeError:
                _log_block_holders(sched)
                raise
        finally:
            sched.defer_block_free = True

    EngineCore._reset_caches = _reset_caches
    _flush_loads_of_preempted()
    _hold_pause_for_loads()
    _landed_loads_first()
    _dump_on_stall()




def _log_fs_tier(path) -> None:
    """Diagnostics for vLLM's fs KV-offload tier (dram+ssd path): log every block I/O batch the
    tier's worker threads run, in the kvoff_<instance>.jsonl format of kv_offload_ssd (t_start,
    t_end, dir, bytes) plus `reread_blocks`: blocks this process had already read from the
    tier before (promotions repeated after the CPU tier evicted them). Behaviour is unchanged."""
    import json
    import threading
    import time

    try:
        from vllm.v1.kv_offload.tiering.fs import manager as mod
    except ImportError:
        return
    lock, seen, job = threading.Lock(), set(), [0]

    def wrap(fn, direction):
        def run(paths, view, offsets, block_size, use_o_direct, *a, **kw):
            t0, ok = time.time(), False
            try:
                r = fn(paths, view, offsets, block_size, use_o_direct, *a, **kw)
                ok = True
                return r
            finally:
                t1 = time.time()
                with lock:
                    rec = {"t_start": t0, "t_end": t1, "dir": direction, "job": job[0], "blocks": len(paths),
                           "bytes": len(paths) * block_size, "ok": ok, "store": "fs", "o_direct": bool(use_o_direct)}
                    job[0] += 1
                    if direction == "load":
                        rec["reread_blocks"] = sum(p in seen for p in paths)
                        seen.update(paths)
                    with open(path, "a") as f:
                        f.write(json.dumps(rec) + "\n")
        return run

    mod.batch_load_block = wrap(mod.batch_load_block, "load")
    mod.batch_store_block = wrap(mod.batch_store_block, "store")


def _log_block_holders(sched) -> None:
    """Diagnostics for a failed sleep reset: which requests still hold GPU KV blocks."""
    import json

    from vllm.logger import init_logger

    held = {}
    for mgr in sched.kv_cache_manager.coordinator.single_type_managers:
        for rid, blks in mgr.req_to_blocks.items():
            n = sum(not b.is_null for b in blks)
            if n:
                held[rid] = held.get(rid, 0) + n
    queues = {q: {r.request_id for r in getattr(sched, q, ())} for q in ("running", "waiting", "skipped_waiting")}
    rows = []
    for rid, n in held.items():
        r = sched.requests.get(rid)
        rows.append({"id": rid[-12:], "blocks": n, "status": r.status.name if r is not None else "gone",
                     "queues": [q for q, ids in queues.items() if rid in ids],
                     "recving_done": rid in sched.finished_recving_kv_req_ids,
                     "finished_ids": rid in getattr(sched, "finished_req_ids", ())})
    pool = sched.kv_cache_manager.block_pool
    init_logger("vllm.tiered_restore.reset").warning(
        "RESET FAILED: %s", json.dumps({"free": pool.get_num_free_blocks(), "total": pool.num_gpu_blocks,
                                        "attributed": sum(held.values()), "holders": rows,
                                        "deferred_frees": len(getattr(sched, "deferred_frees", ()))}))

def _landed_loads_first() -> None:
    """vLLM head-of-line deadlock: skipped_waiting also holds plain WAITING requests (e.g. a
    connector lookup that asked to retry). FCFS serves that queue first and the loop breaks on
    the first failed allocation, so a large request at its head that does not fit stops the
    requests behind it whose connector load already landed (they hold their blocks) from being
    promoted; nothing frees and the engine stalls with the KV cache idle. Before each schedule,
    move landed loads to the head of skipped_waiting: they need few new blocks and free them."""
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus

    schedule = Scheduler.schedule

    def schedule_landed_first(self, *a, **kw):
        q = self.skipped_waiting
        if q and self.finished_recving_kv_req_ids:
            ready = [r for r in q if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                     and r.request_id in self.finished_recving_kv_req_ids]
            if ready and q.peek_request() is not ready[0]:
                q.remove_requests(ready)
                for r in reversed(ready):
                    q.prepend_request(r)
        return schedule(self, *a, **kw)

    Scheduler.schedule = schedule_landed_first

def _dump_on_stall(after_s=60.0, every_s=300.0) -> None:
    """Diagnostics: when requests wait but no step schedules a token for `after_s` seconds,
    log the scheduler and offloading-connector state (once per `every_s`)."""
    import json
    import time

    from vllm.logger import init_logger
    from vllm.v1.core.sched.scheduler import Scheduler

    logger = init_logger("vllm.tiered_restore.stall")
    schedule = Scheduler.schedule

    def state(self):
        cs = getattr(self.connector, "connector_scheduler", None) if self.connector else None
        reqs = []
        for q in ("waiting", "skipped_waiting"):
            for r in list(getattr(self, q, [])):
                d = {"q": q, "id": r.request_id[-12:], "status": r.status.name,
                     "computed": r.num_computed_tokens, "prompt": r.num_prompt_tokens,
                     "stale": getattr(r, "num_stale_output_tokens", None),
                     "drop_stale": getattr(r, "drop_stale_output", None)}
                st = cs._req_status.get(r.request_id) if cs else None
                if st is not None:
                    d["jobs"] = sorted(st.transfer_jobs)
                    cnt = {}
                    for gs in st.group_states:
                        for k in gs.offload_keys:
                            res = cs.manager.lookup(k, st.req_context).name
                            cnt[res] = cnt.get(res, 0) + 1
                            if cs._chunks_being_loaded and k in cs._chunks_being_loaded:
                                cnt["being_loaded"] = cnt.get("being_loaded", 0) + 1
                    d["lookup"] = cnt
                reqs.append(d)
        out = {"pause": str(self._pause_state), "running": len(self.running), "reqs": reqs,
               "free_blocks": self.kv_cache_manager.block_pool.get_num_free_blocks(),
               "deferred_frees": len(getattr(self, "deferred_frees", ())),
               "seq": [getattr(self, "sched_step_seq", None), getattr(self, "processed_step_seq", None)],
               "finished_recving": len(self.finished_recving_kv_req_ids),
               "now": round(time.monotonic(), 1), "max_running": self.max_num_running_reqs,
               "why": {k: v for k, v in self._why.items() if k in {d["id"] for d in reqs}}}
        if cs:
            out["jobs"] = {j: [v.req_id[-12:], "store" if v.is_store else "load", v.pending_count]
                           for j, v in cs._jobs.items()}
            out["stale_job_threshold"] = cs._stale_job_threshold
            out["chunks_being_loaded"] = len(cs._chunks_being_loaded or ())
        return out

    def instrument(self):
        """Record, per request, the last connector lookup and block allocation results."""
        self._why = {}
        if self.connector is not None:
            match = self.connector.get_num_new_matched_tokens

            def get_num_new_matched_tokens(request, *a, **kw):
                ret = match(request, *a, **kw)
                self._why.setdefault(request.request_id[-12:], {})["match"] = [str(ret), round(time.monotonic(), 1)]
                return ret
            self.connector.get_num_new_matched_tokens = get_num_new_matched_tokens
        alloc = self.kv_cache_manager.allocate_slots

        def allocate_slots(request, num_new_tokens, *a, **kw):
            ret = alloc(request, num_new_tokens, *a, **kw)
            self._why.setdefault(request.request_id[-12:], {})["alloc"] = [
                num_new_tokens, ret is not None, self.kv_cache_manager.block_pool.get_num_free_blocks(),
                round(time.monotonic(), 1)]
            return ret
        self.kv_cache_manager.allocate_slots = allocate_slots

    def schedule_watch(self, *a, **kw):
        if not hasattr(self, "_why"):
            instrument(self)
        out = schedule(self, *a, **kw)
        now = time.monotonic()
        if out.total_num_scheduled_tokens > 0 or not (self.waiting or self.skipped_waiting):
            self._stall_t0 = None
        elif getattr(self, "_stall_t0", None) is None:
            self._stall_t0 = now
        elif now - self._stall_t0 > after_s and now - getattr(self, "_stall_dump_t", 0) > every_s:
            self._stall_dump_t = now
            try:
                logger.warning("STALL %.0f s: %s", now - self._stall_t0, json.dumps(state(self), default=str))
            except Exception:
                logger.exception("stall dump failed")
        return out

    Scheduler.schedule = schedule_watch


def _loading(sched):
    from vllm.v1.request import RequestStatus

    return [r for r in sched.requests.values() if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS]


def _hold_pause_for_loads() -> None:
    """vLLM cannot reset the KV cache while a request waits for an async connector load
    (reset_prefix_cache raises "... running requests waiting for remote KV transfer ...").
    While a pause (sleep) is pending, report work until every such load has landed:
    the engine keeps stepping with a zero token budget (nothing is scheduled, so the frozen
    requests stay frozen) and the worker reports the finished loads."""
    from vllm.v1.core.sched.interface import PauseState
    from vllm.v1.core.sched.scheduler import Scheduler

    get_num = Scheduler.get_num_unfinished_requests

    def get_num_unfinished_requests(self) -> int:
        n = get_num(self)
        if n == 0 and self._pause_state != PauseState.UNPAUSED and self.connector is not None:
            n = sum(r.request_id not in self.finished_recving_kv_req_ids for r in _loading(self))
        return n

    Scheduler.get_num_unfinished_requests = get_num_unfinished_requests


def _drop_finished_loads(sched) -> None:
    """Before the sleep's KV reset: requests whose connector load has landed
    (_hold_pause_for_loads) still hold their GPU blocks. Promote them as the scheduler would,
    then release the blocks so they look like any other waiting request; after the wake they
    look the prefix up again (the connector cache is kept)."""
    if getattr(sched, "connector", None) is None:
        return
    for r in _loading(sched):
        if r.request_id not in sched.finished_recving_kv_req_ids:
            raise RuntimeError(f"sleep reset with connector load of {r.request_id} still in flight")
        sched._try_promote_blocked_waiting_request(r)
        sched.kv_cache_manager.free(r)
        r.num_computed_tokens = 0
        # The async load put it in _inflight_prefills; left there, its full sequence stays
        # reserved, and on its next async-load admission it reserves its own blocks against
        # itself (allocate_slots fails forever with the KV cache empty: engine stall).
        sched._inflight_prefills.discard(r)
        # It sits in skipped_waiting (the queue of blocked requests), which FCFS serves first.
        # Now unblocked but without blocks, it needs a full allocation; failing it there breaks
        # the scheduling loop before the loads behind it (already landed, holding blocks) are
        # promoted, so nothing frees and the engine stalls. Put it at the head of `waiting`.
        if r in sched.skipped_waiting:
            sched.skipped_waiting.remove_request(r)
            sched.waiting.prepend_request(r)


def _flush_loads_of_preempted() -> None:
    """Without the connector reset, a request whose offload load is still in flight when the
    sleep preempts it keeps that load job, and the next schedule after the wake hits
    `assert self._jobs[any_jid].is_store` in OffloadingConnectorScheduler.build_connector_meta.
    Flush its jobs (load included) like the store jobs of any preempted request: the worker
    waits for them before the blocks are reused, and the request recomputes when rescheduled."""
    import inspect
    import textwrap

    from vllm.distributed.kv_transfer.kv_connector.v1.offloading import scheduler as mod

    cls = mod.OffloadingConnectorScheduler
    src = textwrap.dedent(inspect.getsource(cls.build_connector_meta))
    old = "assert self._jobs[any_jid].is_store\n"
    if src.count(old) != 1:
        raise RuntimeError("OffloadingConnectorScheduler.build_connector_meta changed; "
                           "re-check the preempted-load patch")
    ns = {}
    exec(compile(src.replace(old, "pass\n"), inspect.getsourcefile(cls), "exec"), vars(mod), ns)
    cls.build_connector_meta = ns["build_connector_meta"]


def _append_json(path, rec) -> None:
    import json
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _log_request_stats(path) -> None:
    """One line per finished request (frontend process): vLLM's own per-request timings."""
    import time
    from vllm.v1.metrics.stats import IterationStats

    orig = IterationStats.update_from_finished_request

    def update_from_finished_request(self, finish_reason, request_id, num_prompt_tokens, max_tokens_param,
                                     req_stats, num_cached_tokens=0):
        try:
            _append_json(path, {
                "t": time.time(), "request_id": request_id, "arrival_t": req_stats.arrival_time,
                "queue_s": req_stats.scheduled_ts - req_stats.queued_ts,
                "sched_to_first_s": req_stats.first_token_ts - req_stats.scheduled_ts,
                "decode_s": req_stats.last_token_ts - req_stats.first_token_ts,
                "first_token_latency_s": req_stats.first_token_latency,
                "num_preemptions": req_stats.num_preemptions, "num_prompt_tokens": num_prompt_tokens,
                "num_cached_tokens": num_cached_tokens, "num_generation_tokens": req_stats.num_generation_tokens})
        except Exception:
            pass
        return orig(self, finish_reason, request_id, num_prompt_tokens, max_tokens_param, req_stats,
                    num_cached_tokens)

    IterationStats.update_from_finished_request = update_from_finished_request


def _log_kv_transfers(path) -> None:
    """One line per OffloadingConnector job (worker process): kind, req, submit/finish wall times, size."""
    import time
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import OffloadingConnectorWorker

    submitted = {}  # job id -> (kind, req id, submit time, blocks)
    start, finished = OffloadingConnectorWorker.start_kv_transfers, OffloadingConnectorWorker.get_finished

    def start_kv_transfers(self, metadata):
        now = time.time()
        for job_id, src, dst in self._unsubmitted_store_jobs:
            submitted[job_id] = ("store", None, now, len(getattr(src, "block_ids", [])))
        for job_id, entry in metadata.load_jobs.items():
            submitted[job_id] = ("load", entry.req_id, now, len(getattr(entry.dst_spec, "block_ids", [])))
        return start(self, metadata)

    def get_finished(self, finished_req_ids):
        results = self.worker.get_finished()
        now = time.time()
        for r in results:
            kind, req, t0, nb = submitted.pop(r.job_id, (None, None, None, 0))
            if kind is None:  # not seen at submit: the load-job table still holds loads (popped below)
                req = self._load_jobs.get(r.job_id)
                kind = "load" if req is not None else "store"
            _append_json(path, {"job": r.job_id, "kind": kind, "req_id": req, "submit_t": t0, "seen_done_t": now,
                                "transfer_s": r.transfer_time, "bytes": r.transfer_size, "blocks": nb,
                                "ok": r.success})
        worker, self.worker = self.worker, _Replay(self.worker, results)
        try:
            return finished(self, finished_req_ids)
        finally:
            self.worker = worker

    OffloadingConnectorWorker.start_kv_transfers = start_kv_transfers
    OffloadingConnectorWorker.get_finished = get_finished


class _Replay:
    """Wraps an OffloadingWorker so get_finished() returns results already collected."""

    def __init__(self, worker, results):
        self._w, self._r = worker, results

    def get_finished(self):
        r, self._r = self._r, []
        return r

    def __getattr__(self, name):
        return getattr(self._w, name)


# group_id -> tensors returned by kvcached's create_kv_tensors
KV_TENSORS: dict[int, list] = {}


def _record_kvcached_tensors() -> None:
    try:
        from kvcached.integration.vllm import interfaces
    except ImportError:
        return
    create = interfaces.create_kv_tensors

    def create_kv_tensors(*args, group_id: int = 0, **kwargs):
        tensors = create(*args, group_id=group_id, **kwargs)
        KV_TENSORS[group_id] = list(tensors)
        return tensors

    interfaces.create_kv_tensors = create_kv_tensors
