"""Player progress: XP, rank, star ratings, discoveries and achievements.

Stored as JSON on disk (atomic write), keyed by a *pilot name* slug, so a
player keeps their progress across browser refreshes and server restarts.
There are no passwords: this is a classroom game, not an account system.
"""
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .levels import LEVELS, LEVEL_BY_ID, rank_for

STORE_PATH = Path(os.environ.get("FORGE_PROGRESS_FILE",
                                 Path(__file__).resolve().parent.parent / "storage_data" / "progress.json"))

DISCOVERY_XP = 10
STAR_XP = 25

ACHIEVEMENTS = {
    "first_spark": ("First Spark", "Finish your first training run.", "✨"),
    "tiny_mighty": ("Tiny but Mighty", "Reach 85% test accuracy with fewer than 1,500 parameters.", "🐜"),
    "pool_master": ("Pool Master", "Try Max, Min and Average pooling.", "🌊"),
    "optimizer_whisperer": ("Optimizer Whisperer", "Train with GD, Momentum, RMSprop and Adam.", "🎛️"),
    "gradient_guardian": ("Gradient Guardian", "Pass a numerical gradient check on your own network.", "🛡️"),
    "spectrum_walker": ("Spectrum Walker", "Train on a 3-channel (colour) dataset.", "🌈"),
    "perfectionist": ("Perfectionist", "Earn 3 stars on any quest.", "⭐"),
    "overfit_slayer": ("Overfit Slayer", "Clear Overfit Arena with a train/validation gap under 5 points.", "🗡️"),
    "cartographer": ("Cartographer", "Discover every block type, optimizer and dataset.", "🗺️"),
    "grandmaster": ("Grandmaster", "Clear all seven quests.", "👑"),
}

ALL_DISCOVERIES = (
    [f"block:{b}" for b in ("flatten", "dense", "conv", "maxpool", "minpool", "avgpool", "gap")]
    + [f"optimizer:{o}" for o in ("gd", "momentum", "rmsprop", "adam")]
    + [f"dataset:{d}" for d in ("shapes", "shapes_rgb", "mnist")]
)


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9_-]+", "-", name.strip().lower()).strip("-")
    return (s or "guest")[:32]


class ProgressStore:
    def __init__(self, path: Path = STORE_PATH):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._data: Dict[str, Any] = {}
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                self._data = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=1)
        os.replace(tmp, self.path)

    def player(self, name: str) -> Dict[str, Any]:
        pid = slug(name)
        with self._lock:
            if pid not in self._data:
                self._data[pid] = {
                    "id": pid, "name": name.strip()[:32] or "Guest", "xp": 0, "completed": {},
                    "discoveries": [], "achievements": [], "runs": 0, "created": time.time(),
                    "free_mode": False, "gradient_checks": 0,
                }
                self._save()
            return self._data[pid]

    # --------------------------------------------------------------- views
    def unlocked_level_ids(self, p: Dict[str, Any]) -> List[int]:
        done = {int(k) for k in p["completed"]}
        ids = [1]
        for l in LEVELS[1:]:
            if (l["id"] - 1) in done:
                ids.append(l["id"])
        return ids

    def view(self, name: str) -> Dict[str, Any]:
        p = self.player(name)
        unlocked = LEVELS if p.get("free_mode") else None
        ids = self.unlocked_level_ids(p)
        levels = []
        for l in LEVELS:
            c = p["completed"].get(str(l["id"]))
            levels.append({
                "id": l["id"], "name": l["name"], "icon": l["icon"], "color": l["color"],
                "unlocked": bool(unlocked) or l["id"] in ids,
                "stars": c["stars"] if c else 0, "best": c["best"] if c else None,
                "attempts": c["attempts"] if c else 0,
            })
        return {
            "player": {"id": p["id"], "name": p["name"], "xp": p["xp"], "runs": p["runs"],
                       "free_mode": p.get("free_mode", False), "rank": rank_for(p["xp"])},
            "levels": levels,
            "achievements": [
                {"id": k, "name": v[0], "desc": v[1], "icon": v[2], "earned": k in p["achievements"]}
                for k, v in ACHIEVEMENTS.items()
            ],
            "discoveries": p["discoveries"], "total_discoveries": len(ALL_DISCOVERIES),
            "total_stars": sum(c["stars"] for c in p["completed"].values()),
        }

    def is_unlocked(self, name: str, level_id: int) -> bool:
        p = self.player(name)
        return bool(p.get("free_mode")) or level_id in self.unlocked_level_ids(p)

    def set_free_mode(self, name: str, on: bool) -> None:
        with self._lock:
            self.player(name)["free_mode"] = bool(on)
            self._save()

    def unlocked_features(self, name: str) -> List[str]:
        p = self.player(name)
        feats: List[str] = []
        for lid in p["completed"]:
            feats.extend(LEVEL_BY_ID[int(lid)]["unlocks"])
        return sorted(set(feats))

    # ------------------------------------------------------------- events
    def _award(self, p, achievement_id: str, new: List[str]) -> None:
        if achievement_id not in p["achievements"]:
            p["achievements"].append(achievement_id)
            new.append(achievement_id)

    def record_run(self, name: str, summary: Dict[str, Any]) -> Dict[str, Any]:
        """Called for every finished run (sandbox or quest): discoveries + achievements."""
        cfg = summary["config"]
        found = {f"block:{b['type']}" for b in cfg["blocks"]}
        found |= {f"optimizer:{cfg['optimizer']}", f"dataset:{cfg['dataset']}"}
        new_ach: List[str] = []
        with self._lock:
            p = self.player(name)
            p["runs"] += 1
            fresh = sorted(found - set(p["discoveries"]))
            p["discoveries"].extend(fresh)
            xp = DISCOVERY_XP * len(fresh)
            p["xp"] += xp
            f = summary["final"]
            self._award(p, "first_spark", new_ach)
            if f["test_acc"] >= 0.85 and summary["n_params"] < 1500:
                self._award(p, "tiny_mighty", new_ach)
            if {"block:maxpool", "block:minpool", "block:avgpool"} <= set(p["discoveries"]):
                self._award(p, "pool_master", new_ach)
            if {f"optimizer:{o}" for o in ("gd", "momentum", "rmsprop", "adam")} <= set(p["discoveries"]):
                self._award(p, "optimizer_whisperer", new_ach)
            if summary["dataset"]["channels"] >= 3:
                self._award(p, "spectrum_walker", new_ach)
            if set(ALL_DISCOVERIES) <= set(p["discoveries"]):
                self._award(p, "cartographer", new_ach)
            self._save()
        return {"new_discoveries": fresh, "discovery_xp": xp, "new_achievements": self._ach_info(new_ach)}

    def record_level(self, name: str, level: Dict[str, Any], ev: Dict[str, Any], summary: Dict[str, Any]) -> Dict[str, Any]:
        new_ach: List[str] = []
        xp = 0
        with self._lock:
            p = self.player(name)
            key = str(level["id"])
            c = p["completed"].get(key) or {"stars": 0, "best": None, "attempts": 0}
            c["attempts"] += 1
            first_clear = ev["passed"] and c["stars"] == 0
            old_stars = c["stars"]
            if ev["passed"]:
                if first_clear:
                    xp += level["xp"]
                xp += STAR_XP * max(0, ev["stars"] - old_stars)
                c["stars"] = max(c["stars"], ev["stars"])
                better = c["best"] is None or (
                    ev["value"] >= c["best"] if level["primary"]["op"] == ">=" else ev["value"] <= c["best"])
                if better:
                    c["best"] = ev["value"]
            if ev["passed"]:
                p["completed"][key] = c
            elif key in p["completed"]:
                p["completed"][key] = c
            p["xp"] += xp
            if ev["stars"] == 3:
                self._award(p, "perfectionist", new_ach)
            if level["id"] == 5 and ev["passed"] and summary["final"]["gap"] <= 0.05:
                self._award(p, "overfit_slayer", new_ach)
            if all(str(l["id"]) in p["completed"] for l in LEVELS):
                self._award(p, "grandmaster", new_ach)
            self._save()
            return {
                "xp_gained": xp, "first_clear": first_clear, "total_xp": p["xp"],
                "rank": rank_for(p["xp"]),
                "unlocked_next": (level["id"] + 1) if first_clear and level["id"] < len(LEVELS) else None,
                "new_unlocks": level["unlocks"] if first_clear else [],
                "new_achievements": self._ach_info(new_ach),
            }

    def record_gradient_check(self, name: str, ok: bool) -> Dict[str, Any]:
        new_ach: List[str] = []
        with self._lock:
            p = self.player(name)
            p["gradient_checks"] = p.get("gradient_checks", 0) + 1
            if ok:
                self._award(p, "gradient_guardian", new_ach)
            self._save()
        return {"new_achievements": self._ach_info(new_ach)}

    @staticmethod
    def _ach_info(ids: List[str]) -> List[Dict[str, str]]:
        return [{"id": i, "name": ACHIEVEMENTS[i][0], "desc": ACHIEVEMENTS[i][1], "icon": ACHIEVEMENTS[i][2]} for i in ids]


progress = ProgressStore()
