"""Easter eggs: hidden achievements stay hidden until earned and are awarded server-side."""
from tests.test_api import CONV, FLAT, P, POOL, client, wait


def _run(player, label="", seed=0, lr=None, blocks=None, epochs=1):
    cfg = {"dataset": "shapes", "n_train": 120, "blocks": blocks or [CONV, POOL, FLAT], "optimizer": "adam",
           "epochs": epochs, "seed": seed}
    if lr is not None:
        cfg["lr"] = lr
    r = client.post(f"{P}/train/start", json={"player": player, "label": label, "config": cfg})
    assert r.status_code == 200, r.text
    return wait(r.json()["job_id"])


def _ids(state):
    return [a["id"] for a in state["awards"]["run"]["new_achievements"]]


def test_secrets_hidden_until_earned():
    v = client.get(f"{P}/game/player", params={"name": "t-hidden"}).json()
    assert v["secrets_earned"] == [] and v["secrets_remaining"] >= 10
    assert all(not a["hidden"] for a in v["achievements"])


def test_seed_42_label_and_leet_lr_award_secrets():
    s = _run("t-eggs", label="Rubber DUCK run", seed=42, lr=0.1337)
    ids = _ids(s)
    assert {"answer_42", "leet", "rubber_duck"} <= set(ids)
    assert all(a["secret"] for a in s["awards"]["run"]["new_achievements"] if a["id"] in ("answer_42", "leet"))
    v = client.get(f"{P}/game/player", params={"name": "t-eggs"}).json()
    assert {x["id"] for x in v["secrets_earned"]} >= {"answer_42", "leet", "rubber_duck"}
    # awarded once only
    assert "answer_42" not in _ids(_run("t-eggs", seed=42))


def test_linear_thinker_single_layer():
    s = _run("t-linear", blocks=[FLAT], epochs=3)
    if s["summary"]["final"]["test_acc"] >= 0.5:
        assert "linear_thinker" in _ids(s)


def test_client_side_codes_and_unknown_codes():
    r = client.post(f"{P}/game/secret", json={"player": "t-code", "code": "konami"}).json()
    assert r["xp"] == 50 and r["new_achievements"][0]["id"] == "konami"
    assert client.post(f"{P}/game/secret", json={"player": "t-code", "code": "konami"}).json()["xp"] == 0
    assert client.post(f"{P}/game/secret", json={"player": "t-code", "code": "nope"}).json()["new_achievements"] == []


def test_pioneer_name_and_teapot():
    v = client.get(f"{P}/game/player", params={"name": "Yann LeCun"}).json()
    assert v["player"]["pioneer"]["title"] == "Lord of the Convolution"
    assert "namesake" in [a["id"] for a in v["secrets_earned"]]
    assert client.get(f"{P}/game/teapot").status_code == 418
