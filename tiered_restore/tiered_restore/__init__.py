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
            reset_caches(self, reset_running_requests=reset_running_requests, reset_connector=False)
        finally:
            sched.defer_block_free = True

    EngineCore._reset_caches = _reset_caches
    _flush_loads_of_preempted()
    _hold_pause_for_loads()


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
