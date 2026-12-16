"""Thin client for the CNN Forge API."""
import os
from typing import Any, Dict, List, Optional

import requests

BASE = os.environ.get("FORGE_API_URL", "http://localhost:8000").rstrip("/") + "/api/v1"


class ApiError(Exception):
    """Raised with a message that is safe to show to the user."""


def _call(method: str, path: str, **kw) -> Any:
    try:
        r = requests.request(method, BASE + path, timeout=kw.pop("timeout", 60), **kw)
    except requests.exceptions.ConnectionError:
        raise ApiError(f"Cannot reach the Forge backend at {BASE}. Start it with "
                       f"`uvicorn server:app --port 8000` (see README).")
    except requests.exceptions.Timeout:
        raise ApiError("The backend took too long to answer.")
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except Exception:
            detail = r.text
        raise ApiError(str(detail))
    return r.json()


# catalog / data
def catalog() -> Dict[str, Any]:
    return _call("GET", "/catalog")


def dataset_samples(name: str, per_class: int = 2, **opts) -> Dict[str, Any]:
    return _call("GET", f"/datasets/{name}/samples", params={"per_class": per_class, **opts}, timeout=180)


# architecture / training
def analyze(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return _call("POST", "/architecture/analyze", json=cfg, timeout=180)


def start_training(player: str, config: Dict[str, Any], level_id: Optional[int] = None, label: str = "") -> Dict[str, Any]:
    return _call("POST", "/train/start", json={"player": player, "config": config, "level_id": level_id,
                                                "label": label}, timeout=180)


def job(job_id: str) -> Dict[str, Any]:
    return _call("GET", f"/train/{job_id}")


def stop_job(job_id: str) -> None:
    _call("POST", f"/train/{job_id}/stop")


def runs(player: str) -> List[Dict[str, Any]]:
    return _call("GET", "/runs", params={"player": player})


def compare(job_ids: List[str]) -> List[Dict[str, Any]]:
    return _call("POST", "/runs/compare", json={"job_ids": job_ids})


def gradcheck(player: str, config: Dict[str, Any]) -> Dict[str, Any]:
    return _call("POST", "/diagnostics/gradcheck", json={"player": player, "config": config}, timeout=180)


# inspection
def filters(job_id: str) -> Dict[str, Any]:
    return _call("GET", f"/inspect/{job_id}/filters")


def activations(job_id: str, **body) -> Dict[str, Any]:
    return _call("POST", f"/inspect/{job_id}/activations", json=body, timeout=120)


def errors(job_id: str, limit: int = 12) -> Dict[str, Any]:
    return _call("GET", f"/inspect/{job_id}/errors", params={"limit": limit})


def demo_convolve(**body) -> Dict[str, Any]:
    return _call("POST", "/demo/convolve", json=body)


def demo_pool(**body) -> Dict[str, Any]:
    return _call("POST", "/demo/pool", json=body)


# game
def quests() -> List[Dict[str, Any]]:
    return _call("GET", "/game/quests")


def player_view(name: str) -> Dict[str, Any]:
    return _call("GET", "/game/player", params={"name": name})


def secret(player: str, code: str) -> Dict[str, Any]:
    return _call("POST", "/game/secret", json={"player": player, "code": code})


def set_free_mode(player: str, on: bool) -> None:
    _call("POST", "/game/free-mode", json={"player": player, "on": on})


def leaderboard() -> List[Dict[str, Any]]:
    return _call("GET", "/game/leaderboard")


# experiments
def experiment_factors() -> Dict[str, Any]:
    return _call("GET", "/experiments/factors")


def start_experiment(player: str, config: Dict[str, Any], factor: str, values: List[Any], same_lr: bool = False):
    return _call("POST", "/experiments/start", json={"player": player, "config": config, "factor": factor,
                                                      "values": values, "same_lr": same_lr}, timeout=120)


def experiment(experiment_id: str) -> Dict[str, Any]:
    return _call("GET", f"/experiments/{experiment_id}")
