"""Background job manager: training never blocks the HTTP server.

A job runs in its own thread; the UI polls ``snapshot()`` for live progress
(epoch, batch fraction, learning curves) and can request a stop, which the
training loop honours between mini-batches.
"""
import threading
import time
import uuid
from collections import OrderedDict
from typing import Any, Dict, List, Optional

import numpy as np

from . import runner

MAX_KEPT_JOBS = 60
MAX_CONCURRENT = 2


class Job:
    def __init__(self, session: str, cfg: Dict[str, Any], level_id: Optional[int] = None,
                 label: str = "", experiment_id: Optional[str] = None):
        self.id = uuid.uuid4().hex[:12]
        self.session = session
        self.cfg = cfg
        self.level_id = level_id
        self.label = label
        self.experiment_id = experiment_id
        self.state = "queued"           # queued | running | done | stopped | failed
        self.epoch = 0
        self.total_epochs = cfg["epochs"]
        self.batch_frac = 0.0
        self.history: Dict[str, List[float]] = {k: [] for k in
                                                ("epoch", "train_loss", "train_acc", "val_loss", "val_acc", "time")}
        self.summary: Optional[Dict[str, Any]] = None
        self.error: Optional[str] = None
        self.model = None
        self.dataset = None
        self.snapshots: Dict[int, Dict[str, np.ndarray]] = {}
        self.stop_flag = threading.Event()
        self.created = time.time()
        self.started: Optional[float] = None
        self.finished: Optional[float] = None
        self.result_hook = None          # called once with the finished job
        self.awards: Dict[str, Any] = {}  # XP / achievements granted when the run finished
        self.factor_value: Any = None     # value of the varied factor (experiments only)

    def snapshot(self, with_summary: bool = False) -> Dict[str, Any]:
        d = {
            "job_id": self.id, "state": self.state, "label": self.label, "level_id": self.level_id,
            "epoch": self.epoch, "total_epochs": self.total_epochs, "batch_frac": self.batch_frac,
            "history": self.history, "error": self.error, "experiment_id": self.experiment_id,
            "elapsed": (time.time() - self.started) if self.started else 0.0,
            "config": self.cfg,
        }
        if with_summary or self.state in ("done", "stopped"):
            d["summary"] = self.summary
        return d


class JobManager:
    def __init__(self):
        self.jobs: "OrderedDict[str, Job]" = OrderedDict()
        self._lock = threading.Lock()
        self._slots = threading.Semaphore(MAX_CONCURRENT)

    def submit(self, job: Job) -> Job:
        with self._lock:
            self.jobs[job.id] = job
            while len(self.jobs) > MAX_KEPT_JOBS:
                for jid, j in self.jobs.items():
                    if j.state in ("done", "stopped", "failed"):
                        del self.jobs[jid]
                        break
                else:
                    break
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    def get(self, job_id: str) -> Optional[Job]:
        return self.jobs.get(job_id)

    def list(self, session: str) -> List[Job]:
        return [j for j in self.jobs.values() if j.session == session]

    def stop(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if job and job.state in ("queued", "running"):
            job.stop_flag.set()
            return True
        return False

    # ------------------------------------------------------------------
    def _run(self, job: Job) -> None:
        with self._slots:
            if job.stop_flag.is_set():
                job.state = "stopped"
                return
            job.state = "running"
            job.started = time.time()

            def on_epoch(row):
                for k, v in row.items():
                    job.history[k].append(v)
                job.epoch = int(row["epoch"])
                job.batch_frac = 0.0

            def on_batch(epoch, b, nb, loss):
                job.batch_frac = b / nb

            try:
                model, ds, summary = runner.execute(
                    job.cfg, on_epoch=on_epoch, on_batch=on_batch, should_stop=job.stop_flag.is_set,
                )
                job.model, job.dataset, job.summary = model, ds, summary
                job.state = "stopped" if job.stop_flag.is_set() else "done"
            except Exception as e:  # surfaced to the UI in plain language
                job.state = "failed"
                job.error = str(e)
            finally:
                job.finished = time.time()
                if job.result_hook:
                    try:
                        job.result_hook(job)
                    except Exception:
                        pass


manager = JobManager()
