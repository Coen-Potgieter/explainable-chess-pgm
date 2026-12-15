"""JSON-in, JSON-out API used by the browser demo (web/), which runs this file in Pyodide.

It reuses the exact feature and explanation code of the research pipeline. Only numpy and
python-chess are needed. The model bundle holds posterior draws of W (S, B, P, F) plus the
training standardiser.
"""

from __future__ import annotations

import json

import chess
import numpy as np

from ecp.explain import PHRASES, featurize, pair_contrast
from ecp.features import FEATURES, game_phase

PHASES = ["opening", "middlegame", "endgame"]
BAND_LABELS = ["1000-1199", "1200-1399", "1400-1599", "1600-1799", "1800-1999", "2000-2199", "2200-2399"]


class Model:
    def __init__(self, W_draws: np.ndarray, mean: np.ndarray, std: np.ndarray,
                 identified: np.ndarray | None = None):
        self.W = np.asarray(W_draws, dtype=np.float64)  # (S, B, P, F)
        # (B, P, F): the feature varied in enough training positions of that cell for the
        # weight to be learned from data rather than from the prior.
        self.identified = np.ones(self.W.shape[1:], bool) if identified is None else np.asarray(identified, bool)
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)

    @classmethod
    def from_bundle(cls, meta_json: str, weights: bytes) -> "Model":
        meta = json.loads(meta_json)
        assert meta["features"] == FEATURES, "model bundle features do not match ecp.features"
        W = np.frombuffer(weights, dtype="<f4").reshape(meta["shape"])
        ident = np.array(meta["identified"], bool) if "identified" in meta else None
        return cls(W, np.array(meta["mean"]), np.array(meta["std"]), ident)


MODEL: Model | None = None


def init(meta_json: str, weights: bytes) -> None:
    global MODEL
    MODEL = Model.from_bundle(meta_json, weights)


def _m() -> Model:
    if MODEL is None:
        raise RuntimeError("call init() with a model bundle first")
    return MODEL


def _board(fen: str, history: list[str]) -> tuple[chess.Board, int | None]:
    """Board after playing `history` (UCI) from `fen`, and the last capture square."""
    b = chess.Board(fen)
    last_cap = None
    for u in history:
        m = chess.Move.from_uci(u)
        last_cap = m.to_square if b.is_capture(m) else None
        b.push(m)
    return b, last_cap


def _view(b: chess.Board, last_cap: int | None):
    p = PHASES.index(game_phase(b))
    return featurize(b, _m().mean, _m().std, p, last_cap)


def _probs_all_bands(view) -> np.ndarray:
    """(B, n_moves) posterior-predictive move probabilities for every band."""
    U = np.einsum("sbf,nf->sbn", _m().W[:, :, view.phase_idx], view.X.astype(np.float64))
    U -= U.max(-1, keepdims=True)
    P = np.exp(U)
    P /= P.sum(-1, keepdims=True)
    return P.mean(0)


def _status(b: chess.Board) -> str:
    if b.is_checkmate():
        return "checkmate"
    if b.is_stalemate():
        return "stalemate"
    if b.is_insufficient_material() or b.can_claim_draw():
        return "draw"
    return "check" if b.is_check() else "normal"


def _contrast_json(view, con, band_weak: int, band_strong: int) -> dict:
    b = view.board
    terms = []
    for t in con.terms:
        if abs(t.mean) < 0.01:  # the two moves do not differ on this feature
            continue
        more_is_strong = t.dx > 0
        terms.append({
            "feature": t.feature,
            "phrase": "castles" if t.feature == "castles" else PHRASES[t.feature],
            "mean": t.mean, "q05": t.q05, "q95": t.q95, "credible": t.credible,
            "more": b.san(con.move_strong) if more_is_strong else b.san(con.move_weak),
            "less": b.san(con.move_weak) if more_is_strong else b.san(con.move_strong),
            "v_more": t.raw_a if more_is_strong else t.raw_c,
            "v_less": t.raw_c if more_is_strong else t.raw_a,
            "strong_likes": t.dw > 0,
            "identified": bool(_m().identified[band_weak, view.phase_idx, FEATURES.index(t.feature)]
                               and _m().identified[band_strong, view.phase_idx, FEATURES.index(t.feature)]),
        })
    return {
        "band_weak": band_weak, "band_strong": band_strong,
        "move_strong": con.move_strong.uci(), "san_strong": b.san(con.move_strong),
        "move_weak": con.move_weak.uci(), "san_weak": b.san(con.move_weak),
        "p_strong": [con.p_strong[band_weak], con.p_strong[band_strong]],
        "p_weak": [con.p_weak[band_weak], con.p_weak[band_strong]],
        "terms": terms,
    }


def analyse(fen: str, history_json: str = "[]", band_weak: int = 1, band_strong: int = 5) -> str:
    """Everything the explorer panel needs for one position."""
    b, last_cap = _board(fen, json.loads(history_json))
    out = {"fen": b.fen(), "turn": "w" if b.turn else "b", "status": _status(b), "moves": []}
    if out["status"] in ("checkmate", "stalemate") or b.legal_moves.count() == 0:
        return json.dumps(out)
    view = _view(b, last_cap)
    probs = _probs_all_bands(view)
    out["phase"] = PHASES[view.phase_idx]
    order = np.argsort(-probs[band_weak])
    out["moves"] = [{"uci": view.moves[i].uci(), "san": b.san(view.moves[i]), "p": probs[:, i].round(5).tolist()}
                    for i in order]
    a, c = int(probs[band_strong].argmax()), int(probs[band_weak].argmax())
    out["contrast"] = None if a == c else _contrast_json(
        view, pair_contrast(view, _m().W, band_weak, band_strong, a, c), band_weak, band_strong)
    return json.dumps(out)


def why(fen: str, history_json: str, band: int, move_uci: str, vs_uci: str, top: int = 5) -> str:
    """Why does `band` rate move a above (or below) move c: per-feature terms of U(a) - U(c)."""
    b, last_cap = _board(fen, json.loads(history_json))
    view = _view(b, last_cap)
    ucis = [m.uci() for m in view.moves]
    a, c = ucis.index(move_uci), ucis.index(vs_uci)
    contrib = _m().W[:, band, view.phase_idx] * (view.X[a] - view.X[c])  # (S, F)
    mean = contrib.mean(0)
    lo, hi = np.percentile(contrib, [5, 95], axis=0)
    order = np.argsort(-np.abs(mean))[:top]
    return json.dumps({
        "san_a": b.san(view.moves[a]), "san_c": b.san(view.moves[c]), "total": float(mean.sum()),
        "terms": [{"feature": FEATURES[i], "phrase": PHRASES[FEATURES[i]], "mean": float(mean[i]),
                   "q05": float(lo[i]), "q95": float(hi[i]),
                   "v_a": float(view.raw[a, i]), "v_c": float(view.raw[c, i])} for i in order],
    })


def bot_move(fen: str, history_json: str, band: int, seed: int) -> str:
    """Sample a move as a player of `band` would: draw W from the posterior, then a move."""
    b, last_cap = _board(fen, json.loads(history_json))
    view = _view(b, last_cap)
    rng = np.random.default_rng(seed)
    W = _m().W[rng.integers(len(_m().W)), band, view.phase_idx]
    u = view.X.astype(np.float64) @ W
    p = np.exp(u - u.max())
    p /= p.sum()
    i = int(rng.choice(len(p), p=p))
    return json.dumps({"uci": view.moves[i].uci(), "san": b.san(view.moves[i]), "p": float(p[i])})


def coach(fen: str, history_json: str, played_uci: str, band_you: int, band_coach: int) -> str:
    """Feedback on a move just played: how likely each band was to play it, and, if the
    coach band prefers another move, why the coach band prefers it more than your band."""
    b, last_cap = _board(fen, json.loads(history_json))
    view = _view(b, last_cap)
    probs = _probs_all_bands(view)
    ucis = [m.uci() for m in view.moves]
    c = ucis.index(played_uci)
    a = int(probs[band_coach].argmax())
    out = {"san_played": b.san(view.moves[c]), "p_played": probs[:, c].round(5).tolist(),
           "rank_coach": int((probs[band_coach] > probs[band_coach, c]).sum()) + 1,
           "san_coach_top": b.san(view.moves[a]), "contrast": None}
    if a != c:
        out["contrast"] = _contrast_json(view, pair_contrast(view, _m().W, band_you, band_coach, a, c),
                                         band_you, band_coach)
    return json.dumps(out)


def legal(fen: str, history_json: str = "[]") -> str:
    b, _ = _board(fen, json.loads(history_json))
    return json.dumps({"fen": b.fen(), "turn": "w" if b.turn else "b", "status": _status(b),
                       "legal": [m.uci() for m in b.legal_moves],
                       "last": json.loads(history_json)[-1:] or None,
                       "check_sq": chess.square_name(b.king(b.turn)) if b.is_check() else None})
