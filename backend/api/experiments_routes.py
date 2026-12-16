"""Controlled-experiment runner: one factor varied, all else fixed, runs in sequence.

Runs execute one after another (not in parallel) so the measured training
times are comparable.
"""
import threading
import time
import uuid
from typing import Any, Dict, List

from fastapi import APIRouter, Body, HTTPException

from experiments import FACTORS, apply_factor
from game import progress
from jobs import Job, manager, runner
from .util import json_safe

router = APIRouter(prefix="/experiments", tags=["experiments"])

EXPERIMENTS: Dict[str, Dict[str, Any]] = {}
MAX_RUNS = 6


def _worker(exp: Dict[str, Any]) -> None:
    for job in exp["jobs"]:
        if exp["stop"].is_set():
            job.state = "stopped"
            continue
        manager.submit(job)
        while job.state in ("queued", "running"):
            if exp["stop"].is_set():
                job.stop_flag.set()
            time.sleep(0.2)
        if job.summary is not None and job.state == "done":
            progress.record_run(exp["player"], job.summary, job.label)
    exp["finished"] = True


@router.get("/factors")
def factors():
    return FACTORS


@router.post("/start")
def start(body: Dict[str, Any] = Body(...)):
    """Body: ``{player, config, factor, values?, same_lr?}``."""
    player = body.get("player") or "guest"
    factor = body.get("factor")
    if factor not in FACTORS:
        raise HTTPException(400, f"Unknown factor. Choose from {list(FACTORS)}.")
    values = body.get("values") or FACTORS[factor]["values"]
    if not 2 <= len(values) <= MAX_RUNS:
        raise HTTPException(400, f"Choose between 2 and {MAX_RUNS} values.")
    base = runner.normalise(body.get("config") or {})
    jobs: List[Job] = []
    eid = uuid.uuid4().hex[:10]
    try:
        for v in values:
            cfg = apply_factor(base, factor, v, bool(body.get("same_lr")))
            cfg = runner.validate(cfg)
            j = Job(player, cfg, None, label=f"{FACTORS[factor]['title']} = {v}", experiment_id=eid)
            j.awards = {}
            j.factor_value = v
            jobs.append(j)
    except (runner.RunRejected, ValueError) as e:
        raise HTTPException(400, str(e))
    exp = {"id": eid, "player": player, "factor": factor, "values": values, "jobs": jobs,
           "stop": threading.Event(), "finished": False, "created": time.time(),
           "base": base}
    EXPERIMENTS[eid] = exp
    threading.Thread(target=_worker, args=(exp,), daemon=True).start()
    return {"experiment_id": eid, "n_runs": len(jobs)}


@router.get("/{experiment_id}")
def status(experiment_id: str):
    exp = EXPERIMENTS.get(experiment_id)
    if exp is None:
        raise HTTPException(404, "Unknown experiment.")
    runs = []
    for j in exp["jobs"]:
        s = j.summary
        runs.append({
            "job_id": j.id, "label": j.label, "value": getattr(j, "factor_value", None), "state": j.state,
            "epoch": j.epoch, "total_epochs": j.total_epochs, "history": j.history, "error": j.error,
            "final": s["final"] if s else None, "n_params": s["n_params"] if s else None,
            "train_time": s["train_time"] if s else None,
        })
    return json_safe({"id": exp["id"], "factor": exp["factor"], "title": FACTORS[exp["factor"]]["title"],
                      "finished": exp["finished"], "runs": runs,
                      "base": {k: exp["base"][k] for k in ("dataset", "optimizer", "lr", "epochs",
                                                           "batch_size", "seed", "init", "blocks")}})


@router.post("/{experiment_id}/stop")
def stop(experiment_id: str):
    exp = EXPERIMENTS.get(experiment_id)
    if exp is None:
        raise HTTPException(404, "Unknown experiment.")
    exp["stop"].set()
    return {"stopping": True}
