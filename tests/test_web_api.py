"""The demo's JSON API, on a synthetic model bundle (no data files needed)."""

import json

import chess
import numpy as np
import pytest

from ecp import web_api
from ecp.features import FEATURES

START = chess.STARTING_FEN


@pytest.fixture(autouse=True)
def bundle():
    rng = np.random.default_rng(0)
    F = len(FEATURES)
    W = rng.normal(scale=0.5, size=(20, 7, 3, F)).astype("<f4")
    W[:, 5, :, FEATURES.index("center_pawn")] += 2.0  # make band 5 love central pawns
    meta = {"features": FEATURES, "shape": list(W.shape), "mean": [0.0] * F, "std": [1.0] * F}
    web_api.init(json.dumps(meta), W.tobytes())


def test_analyse_start_position():
    r = json.loads(web_api.analyse(START, "[]", 1, 5))
    assert r["phase"] == "opening" and len(r["moves"]) == 20
    for b in range(7):
        assert sum(m["p"][b] for m in r["moves"]) == pytest.approx(1.0, abs=1e-3)
    # sorted by the weak band's probability
    p1 = [m["p"][1] for m in r["moves"]]
    assert p1 == sorted(p1, reverse=True)


def test_history_and_terminal_status():
    r = json.loads(web_api.legal(START, json.dumps(["f2f3", "e7e5", "g2g4", "d8h4"])))
    assert r["status"] == "checkmate" and r["legal"] == []
    a = json.loads(web_api.analyse(START, json.dumps(["f2f3", "e7e5", "g2g4", "d8h4"])))
    assert a["status"] == "checkmate" and a["moves"] == []


def test_bot_move_is_legal_and_seeded():
    a = json.loads(web_api.bot_move(START, "[]", 3, 42))
    b = json.loads(web_api.bot_move(START, "[]", 3, 42))
    assert a == b and chess.Move.from_uci(a["uci"]) in chess.Board().legal_moves


def test_coach_and_why_are_consistent():
    c = json.loads(web_api.coach(START, "[]", "a2a3", 1, 5))
    assert c["san_played"] == "a3"
    if c["contrast"]:
        assert c["contrast"]["move_weak"] == "a2a3"
        top = c["contrast"]["move_strong"]
        w = json.loads(web_api.why(START, "[]", 5, top, "a2a3"))
        assert w["san_c"] == "a3" and len(w["terms"]) > 0
