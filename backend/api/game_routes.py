"""Game state: player profile, quests, leaderboard."""
from typing import Any, Dict

from fastapi import APIRouter, Body, HTTPException

from game import LEVELS, LEVEL_BY_ID, progress, rank_for
from .util import json_safe

router = APIRouter(prefix="/game", tags=["game"])


@router.get("/quests")
def quests():
    return json_safe(LEVELS)


@router.get("/quests/{level_id}")
def quest(level_id: int):
    if level_id not in LEVEL_BY_ID:
        raise HTTPException(404, "Unknown quest.")
    return json_safe(LEVEL_BY_ID[level_id])


@router.get("/player")
def player(name: str):
    if not name.strip():
        raise HTTPException(400, "Choose a pilot name.")
    d = progress.view(name)
    d["unlocked_features"] = progress.unlocked_features(name)
    return json_safe(d)


@router.post("/secret")
def secret(body: Dict[str, Any] = Body(...)):
    """Client-side easter eggs report here (the Konami code, words whispered to the Codex)."""
    return json_safe(progress.record_secret(body.get("player", "guest"), str(body.get("code", ""))))


@router.get("/teapot", include_in_schema=False)
def teapot():
    raise HTTPException(418, "I'm a teapot. I cannot brew coffee, but I can forge a CNN. ☕")


@router.post("/free-mode")
def free_mode(body: Dict[str, Any] = Body(...)):
    progress.set_free_mode(body.get("player", "guest"), bool(body.get("on")))
    return {"ok": True}


@router.get("/leaderboard")
def leaderboard(limit: int = 10):
    rows = []
    for p in progress._data.values():
        rows.append({"name": p["name"], "xp": p["xp"], "rank": rank_for(p["xp"])["title"],
                     "stars": sum(c["stars"] for c in p["completed"].values()),
                     "achievements": len(p["achievements"])})
    rows.sort(key=lambda r: (r["xp"], r["stars"]), reverse=True)
    return json_safe(rows[:limit])
