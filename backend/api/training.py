"""Architecture analysis, training jobs and gradient diagnostics."""
from typing import Any, Dict, Optional

import numpy as np
from fastapi import APIRouter, Body, HTTPException

from cnn import Sequential
from cnn.gradcheck import check_model
from cnn.errors import ShapeError
from game import LEVEL_BY_ID, check_constraints, evaluate_level, progress, quest_config
from imgdata import DatasetUnavailable
from jobs import Job, manager, runner
from .util import get_job, json_safe

router = APIRouter(tags=["training"])


@router.post("/architecture/analyze")
def analyze(cfg: Dict[str, Any] = Body(...)):
    """Live dimension check: per-layer shapes, parameters, MACs and receptive field."""
    try:
        est = runner.estimate(cfg)
    except DatasetUnavailable as e:
        raise HTTPException(404, str(e))
    rep = est["report"]
    rep["estimated_seconds"] = est["seconds"]
    rep["n_train"] = est["n_train"]
    return json_safe(rep)


def _finish_hook(player: str, level: Optional[Dict[str, Any]]):
    """Runs in the job thread when training ends: judge quest / award discoveries."""
    def hook(job: Job):
        if job.summary is None or job.state != "done":
            return
        awards = progress.record_run(player, job.summary, job.label)
        job.awards = {"run": awards}
        if level is not None:
            ev = evaluate_level(level, job.summary)
            job.awards["quest"] = {"evaluation": ev, **progress.record_level(player, level, ev, job.summary)}
    return hook


@router.post("/train/start")
def start(body: Dict[str, Any] = Body(...)):
    """Start a training job. Body: ``{player, config, level_id?}``."""
    player = body.get("player") or "guest"
    cfg = dict(body.get("config") or {})
    level = None
    level_id = body.get("level_id")
    if level_id is not None:
        level = LEVEL_BY_ID.get(int(level_id))
        if level is None:
            raise HTTPException(404, "Unknown quest.")
        if not progress.is_unlocked(player, level["id"]):
            raise HTTPException(403, "This quest is still locked. Clear the previous quest first.")
        cfg = quest_config(level, cfg)
        cfg = runner.normalise(cfg)
        problems = check_constraints(level, cfg)
        if problems:
            raise HTTPException(400, " ".join(problems))
    try:
        cfg = runner.validate(cfg)
    except runner.RunRejected as e:
        raise HTTPException(400, str(e))
    except DatasetUnavailable as e:
        raise HTTPException(404, str(e))
    job = Job(player, cfg, level["id"] if level else None, label=body.get("label") or "")
    job.awards = {}
    job.result_hook = _finish_hook(player, level)
    manager.submit(job)
    return json_safe(job.snapshot())


@router.get("/train/{job_id}")
def status(job_id: str):
    job = get_job(job_id)
    d = job.snapshot()
    d["awards"] = getattr(job, "awards", {}) if job.state in ("done", "stopped") else {}
    return json_safe(d)


@router.post("/train/{job_id}/stop")
def stop(job_id: str):
    get_job(job_id)
    return {"stopping": manager.stop(job_id)}


@router.get("/runs")
def list_runs(player: str):
    rows = []
    for j in manager.list(player):
        if j.summary is None:
            continue
        s = j.summary
        rows.append({
            "job_id": j.id, "label": j.label or f"{s['config']['optimizer']} · {s['n_params']} params",
            "level_id": j.level_id, "experiment_id": j.experiment_id, "finished": j.finished,
            "dataset": s["config"]["dataset"], "optimizer": s["config"]["optimizer"],
            "lr": s["config"]["lr"], "epochs": s["epochs_run"], "n_params": s["n_params"],
            "test_acc": s["final"]["test_acc"], "val_acc": s["final"]["val_acc"],
            "gap": s["final"]["gap"], "train_time": s["train_time"],
            "convergence_epoch": s["final"]["convergence_epoch"], "val_loss": s["final"]["val_loss"],
        })
    rows.sort(key=lambda r: r["finished"] or 0, reverse=True)
    return json_safe(rows)


@router.post("/runs/compare")
def compare(body: Dict[str, Any] = Body(...)):
    """Side-by-side metrics and learning curves for several finished runs."""
    out = []
    for jid in body.get("job_ids", []):
        j = get_job(jid)
        if j.summary is None:
            continue
        s = j.summary
        out.append({
            "job_id": jid, "label": j.label or jid, "config": s["config"], "history": s["history"],
            "final": s["final"], "n_params": s["n_params"], "macs": s["macs"],
            "train_time": s["train_time"], "epochs_run": s["epochs_run"],
        })
    return json_safe(out)


@router.post("/diagnostics/gradcheck")
def gradcheck(body: Dict[str, Any] = Body(...)):
    """Numerical vs analytic gradients for the user's own architecture (float64)."""
    cfg = runner.normalise(dict(body.get("config") or {}))
    try:
        ds = runner.load_data(cfg)
        model = Sequential.from_blocks(cfg["blocks"], ds.input_shape, ds.num_classes,
                                       seed=cfg["seed"], init=cfg["init"], dtype=np.float64)
    except (ShapeError, DatasetUnavailable, ValueError) as e:
        raise HTTPException(400, str(e))
    if model.n_params() > 60_000:
        raise HTTPException(400, "Network too large for a quick numerical check (limit 60k parameters).")
    X = ds.X_train[:4].astype(np.float64)
    y = ds.y_train[:4]
    rows = check_model(model, X, y, entries_per_tensor=5)
    ok = all(r["ok"] for r in rows)
    ev = progress.record_gradient_check(body.get("player") or "guest", ok)
    return json_safe({"ok": ok, "rows": rows, **ev})
