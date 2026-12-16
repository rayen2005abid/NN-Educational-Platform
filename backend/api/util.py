"""Small helpers shared by the route modules."""
import math
from typing import Any

import numpy as np
from fastapi import HTTPException

from jobs import manager


def json_safe(obj: Any) -> Any:
    """Recursively convert NumPy scalars/arrays and replace NaN/inf by None."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def get_job(job_id: str):
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown run. It may have been evicted from memory; train again.")
    return job


def get_finished_job(job_id: str):
    job = get_job(job_id)
    if job.model is None:
        raise HTTPException(409, "This run has no trained model yet (still running, or it failed).")
    return job
