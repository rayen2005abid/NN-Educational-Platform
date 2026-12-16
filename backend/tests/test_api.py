"""End-to-end API + game flow (real training on small data)."""
import time

import pytest
from fastapi.testclient import TestClient

from server import app

client = TestClient(app)
P = "/api/v1"

CONV = {"type": "conv", "filters": 8, "kernel_size": 3, "padding": "same", "activation": "relu"}
POOL = {"type": "maxpool", "pool_size": 2}
FLAT = {"type": "flatten"}


def wait(job_id, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = client.get(f"{P}/train/{job_id}").json()
        if s["state"] in ("done", "failed", "stopped"):
            return s
        time.sleep(0.2)
    raise AssertionError("job timed out")


def test_health_and_catalog():
    assert client.get("/health").json()["status"] == "ok"
    c = client.get(f"{P}/catalog").json()
    assert set(c["optimizers"]) == {"gd", "momentum", "rmsprop", "adam"}
    assert {"conv", "maxpool", "minpool", "avgpool", "flatten", "gap", "dense"} <= set(c["blocks"])


def test_analyze_ok_and_error():
    ok = client.post(f"{P}/architecture/analyze", json={"dataset": "shapes_rgb", "blocks": [CONV, POOL, FLAT]}).json()
    assert ok["ok"] and ok["input_shape"] == [3, 16, 16] and ok["num_classes"] == 4
    bad = client.post(f"{P}/architecture/analyze", json={"dataset": "shapes", "blocks": [CONV, {"type": "dense"}]}).json()
    assert not bad["ok"] and "Flatten" in bad["error"]


def test_sandbox_training_job_and_inspection():
    r = client.post(f"{P}/train/start", json={"player": "t-sandbox", "config": {
        "dataset": "shapes", "n_train": 200, "blocks": [CONV, POOL, FLAT], "optimizer": "adam", "epochs": 2}})
    assert r.status_code == 200, r.text
    s = wait(r.json()["job_id"])
    assert s["state"] == "done" and len(s["history"]["epoch"]) == 2
    f = s["summary"]["final"]
    assert 0 <= f["test_acc"] <= 1 and s["summary"]["n_params"] > 0
    assert len(s["summary"]["confusion_matrix"]) == 4
    assert "first_spark" in [a["id"] for a in s["awards"]["run"]["new_achievements"]]

    jid = s["job_id"]
    flt = client.get(f"{P}/inspect/{jid}/filters").json()
    assert flt["layers"][0]["n_filters"] == 8
    act = client.post(f"{P}/inspect/{jid}/activations", json={"split": "test", "index": 0}).json()
    assert act["layers"][0]["type"] == "input" and act["layers"][1]["kind"] == "maps"
    assert abs(sum(act["probs"]) - 1) < 1e-4
    bad_img = client.post(f"{P}/inspect/{jid}/activations", json={"image": [[0.0] * 5] * 5})
    assert bad_img.status_code == 400
    assert client.get(f"{P}/inspect/{jid}/errors").status_code == 200
    runs = client.get(f"{P}/runs", params={"player": "t-sandbox"}).json()
    assert any(r["job_id"] == jid for r in runs)


def test_invalid_runs_are_rejected():
    r = client.post(f"{P}/train/start", json={"player": "t", "config": {"dataset": "shapes", "blocks": [
        {"type": "dense", "units": 4}], "epochs": 2}})
    assert r.status_code == 400 and "Flatten" in r.json()["detail"]
    r = client.post(f"{P}/train/start", json={"player": "t", "config": {"dataset": "mnist", "blocks": [
        {**CONV, "filters": 64}, FLAT], "epochs": 60}})
    assert r.status_code == 400                                         # too expensive


def test_quest_flow_locks_constraints_and_xp():
    player = "t-quest"
    v = client.get(f"{P}/game/player", params={"name": player}).json()
    assert [l["unlocked"] for l in v["levels"]] == [True] + [False] * 6
    locked = client.post(f"{P}/train/start", json={"player": player, "level_id": 2, "config": {"blocks": [CONV, FLAT]}})
    assert locked.status_code == 403
    illegal = client.post(f"{P}/train/start", json={"player": player, "level_id": 1,
                                                    "config": {"blocks": [CONV, FLAT], "optimizer": "gd"}})
    assert illegal.status_code == 400 and "not allowed" in illegal.json()["detail"]
    toomany = client.post(f"{P}/train/start", json={"player": player, "level_id": 1, "config": {
        "blocks": [FLAT, {"type": "dense", "units": 32}], "optimizer": "gd", "epochs": 50}})
    assert toomany.status_code == 400

    r = client.post(f"{P}/train/start", json={"player": player, "level_id": 1, "config": {
        "blocks": [FLAT, {"type": "dense", "units": 32, "activation": "relu"}],
        "optimizer": "momentum", "lr": 0.05, "epochs": 10, "dataset": "mnist"}})   # dataset is forced
    assert r.status_code == 200, r.text
    s = wait(r.json()["job_id"])
    assert s["config"]["dataset"] == "shapes"                                   # server overrides the dataset
    q = s["awards"]["quest"]
    assert q["evaluation"]["passed"] and q["xp_gained"] >= 100
    v = client.get(f"{P}/game/player", params={"name": player}).json()
    assert v["levels"][1]["unlocked"] and v["levels"][0]["stars"] >= 1
    assert v["player"]["xp"] > 100 and "conv" in v["unlocked_features"]


def test_gradcheck_endpoint():
    r = client.post(f"{P}/diagnostics/gradcheck", json={"player": "t-grad", "config": {
        "dataset": "shapes", "blocks": [CONV, POOL, FLAT]}})
    assert r.status_code == 200
    d = r.json()
    assert d["ok"] and len(d["rows"]) >= 3
    assert "gradient_guardian" in [a["id"] for a in d["new_achievements"]]


def test_controlled_experiment():
    base = {"dataset": "shapes", "n_train": 150, "blocks": [CONV, POOL, FLAT], "optimizer": "adam",
            "lr": 0.003, "epochs": 2, "seed": 3}
    r = client.post(f"{P}/experiments/start", json={"player": "t-exp", "config": base,
                                                    "factor": "pooling", "values": ["maxpool", "avgpool"]})
    assert r.status_code == 200, r.text
    eid = r.json()["experiment_id"]
    for _ in range(300):
        d = client.get(f"{P}/experiments/{eid}").json()
        if d["finished"]:
            break
        time.sleep(0.3)
    assert d["finished"] and all(x["state"] == "done" for x in d["runs"])
    # one factor varied: parameter count is identical (pooling has no weights), seed is shared
    assert d["runs"][0]["n_params"] == d["runs"][1]["n_params"]
    assert client.post(f"{P}/experiments/start", json={"player": "t", "config": base, "factor": "nope"}).status_code == 400


def test_no_traceback_leak_and_unknown_job():
    r = client.get(f"{P}/train/doesnotexist")
    assert r.status_code == 404 and "Traceback" not in r.text
