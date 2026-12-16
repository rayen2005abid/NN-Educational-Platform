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

# --- Easter eggs: hidden achievements. They are listed as "???" until earned. ---------------------------------
SECRET_ACHIEVEMENTS = {
    "answer_42": ("The Answer", "Seed 42. So long, and thanks for all the filters. 🐬", "🐬"),
    "leet": ("1337 Learner", "Learning rate 0.1337. Elite descent achieved.", "👾"),
    "flawless": ("Flawless", "100 % on the test set. Suspiciously good... or just good.", "💎"),
    "linear_thinker": ("Linear Thinker", "A single linear layer scored 50 %+. Never underestimate a straight line.", "📏"),
    "lecun_homage": ("Homage to LeCun", "Two 5×5 convolutions, average pooling, tanh: you rebuilt a LeNet.", "🏛️"),
    "rubber_duck": ("Rubber Duck Debugger", "You explained your network to a duck. It nodded.", "🦆"),
    "skynet": ("I'm Sorry, Dave", "Naming a run after a rogue AI is noted. Weights remain friendly.", "🤖"),
    "night_owl": ("Night Owl", "Training between midnight and 5 AM. The GPUs you do not have salute you.", "🦉"),
    "patience": ("Patience of a Saint", "50+ epochs in one run.", "🧘"),
    "konami": ("Konami Coder", "↑ ↑ ↓ ↓ ← → ← → B A", "🎮"),
    "secret_keeper": ("Secret Keeper", "You whispered a word to the Codex and it answered.", "🗝️"),
    "namesake": ("Namesake", "You carry the name of a pioneer of the field.", "🪪"),
}

# Pilot names that the Forge recognises (slug -> (title, one true sentence)).
PIONEERS = {
    "ada-lovelace": ("Countess of Algorithms", "Published what is regarded as the first algorithm for a machine, in 1843."),
    "alan-turing": ("Father of Computing", "Asked 'can machines think?' in 1950 and gave us a test for it."),
    "frank-rosenblatt": ("Perceptron Pioneer", "Built the Mark I perceptron in 1958, the ancestor of every layer here."),
    "marvin-minsky": ("Keeper of the XOR Problem", "His 1969 book with Papert showed what a single perceptron cannot do."),
    "kunihiko-fukushima": ("Neocognitron Architect", "His 1980 Neocognitron introduced the conv + pooling pattern you are building."),
    "yann-lecun": ("Lord of the Convolution", "LeNet-5 (1998) read handwritten digits with the very layers in this Forge."),
    "geoffrey-hinton": ("Godfather of Backprop", "Helped popularise backpropagation in 1986 and shared the 2018 Turing Award."),
    "yoshua-bengio": ("Master of Representations", "Shared the 2018 Turing Award with Hinton and LeCun."),
    "john-hopfield": ("Keeper of the Energy Landscape", "Shared the 2024 Nobel Prize in Physics for foundational neural-network work."),
    "andrej-karpathy": ("Hacker of Micrograd", "Taught a generation to write backprop by hand."),
    "ian-goodfellow": ("Adversary of Networks", "Invented GANs in 2014."),
    "turing": ("Father of Computing", "Asked 'can machines think?' in 1950 and gave us a test for it."),
    "lecun": ("Lord of the Convolution", "LeNet-5 (1998) read handwritten digits with the very layers in this Forge."),
    "hinton": ("Godfather of Backprop", "Helped popularise backpropagation in 1986 and shared the 2018 Turing Award."),
    "lovelace": ("Countess of Algorithms", "Published what is regarded as the first algorithm for a machine, in 1843."),
    "neo": ("The One (Hot-Encoded)", "There is no spoon. There is only the Softmax."),
    "hal-9000": ("Reluctant Optimizer", "I'm sorry, Dave. I'm afraid I can't overfit that."),
    "hal9000": ("Reluctant Optimizer", "I'm sorry, Dave. I'm afraid I can't overfit that."),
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
        pioneer = PIONEERS.get(p["id"])
        if pioneer and "namesake" not in p["achievements"]:
            with self._lock:
                self._award(p, "namesake", [])
                self._save()
        achievements = [
            {"id": k, "name": v[0], "desc": v[1], "icon": v[2], "earned": k in p["achievements"], "hidden": False}
            for k, v in ACHIEVEMENTS.items()
        ]
        secrets = []
        for k, v in SECRET_ACHIEVEMENTS.items():
            if k in p["achievements"]:
                secrets.append({"id": k, "name": v[0], "desc": v[1], "icon": v[2], "earned": True, "hidden": True})
        return {
            "player": {"id": p["id"], "name": p["name"], "xp": p["xp"], "runs": p["runs"],
                       "free_mode": p.get("free_mode", False), "rank": rank_for(p["xp"]),
                       "pioneer": {"title": pioneer[0], "blurb": pioneer[1]} if pioneer else None},
            "levels": levels,
            "achievements": achievements,
            "secrets_earned": secrets,
            "secrets_remaining": len(SECRET_ACHIEVEMENTS) - len(secrets),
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
    def _award(self, p, achievement_id: str, new: List[str], secret: bool = False) -> None:
        if achievement_id not in p["achievements"]:
            p["achievements"].append(achievement_id)
            new.append(achievement_id)

    def _secret_checks(self, p, summary: Dict[str, Any], label: str, new: List[str]) -> None:
        """Easter eggs triggered by the *shape* of a run (kept server-side: nothing to find in the UI source)."""
        import datetime
        cfg, f = summary["config"], summary["final"]
        lab = (label or "").lower()
        kinds = [b["type"] for b in cfg["blocks"]]
        if cfg.get("seed") == 42:
            self._award(p, "answer_42", new, secret=True)
        if abs(float(cfg.get("lr") or 0) - 0.1337) < 1e-9:
            self._award(p, "leet", new, secret=True)
        if f["test_acc"] >= 1.0:
            self._award(p, "flawless", new, secret=True)
        if kinds == ["flatten"] and f["test_acc"] >= 0.5:
            self._award(p, "linear_thinker", new, secret=True)
        convs = [b for b in cfg["blocks"] if b["type"] == "conv"]
        if (len([b for b in convs if b.get("kernel_size") == 5]) >= 2 and kinds.count("avgpool") >= 2
                and any(b.get("activation") == "tanh" for b in convs)) or "lenet" in lab:
            self._award(p, "lecun_homage", new, secret=True)
        if "duck" in lab:
            self._award(p, "rubber_duck", new, secret=True)
        if "skynet" in lab or "hal9000" in lab or "hal 9000" in lab:
            self._award(p, "skynet", new, secret=True)
        if datetime.datetime.now().hour < 5:
            self._award(p, "night_owl", new, secret=True)
        if summary["epochs_run"] >= 50:
            self._award(p, "patience", new, secret=True)

    def record_secret(self, name: str, code: str) -> Dict[str, Any]:
        """Codes sent by the UI for client-side easter eggs (Konami code, whispered Codex words)."""
        mapping = {"konami": ("konami", 50), "whisper": ("secret_keeper", 25)}
        if code not in mapping:
            return {"new_achievements": [], "xp": 0}
        ach, bonus = mapping[code]
        new: List[str] = []
        with self._lock:
            p = self.player(name)
            self._award(p, ach, new, secret=True)
            gained = bonus if new else 0
            p["xp"] += gained
            self._save()
        return {"new_achievements": self._ach_info(new), "xp": gained}

    def record_run(self, name: str, summary: Dict[str, Any], label: str = "") -> Dict[str, Any]:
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
            before = len(new_ach)
            self._secret_checks(p, summary, label, new_ach)
            xp += 30 * (len(new_ach) - before)          # +30 XP per secret found
            p["xp"] += 30 * (len(new_ach) - before)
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
    def _ach_info(ids: List[str]) -> List[Dict[str, Any]]:
        out = []
        for i in ids:
            name, desc, icon = ACHIEVEMENTS.get(i) or SECRET_ACHIEVEMENTS[i]
            out.append({"id": i, "name": name, "desc": desc, "icon": icon, "secret": i in SECRET_ACHIEVEMENTS})
        return out


progress = ProgressStore()
