"""JSON-in, JSON-out API of the v3 browser demo (web/), run in Pyodide.

The final model (docs/design.md §3.14): the official v3f weights (hierarchical, six phase cells;
posterior draws) and variant B's lookahead mixture (depths 1-3 with candidates). Features come from
the research code (ecp.v3features), so the demo computes exactly what was evaluated; the search runs
in WebAssembly (rust/ecp_wasm) and is handed in from JavaScript with `set_search`.

Explanations split a preference exactly. For moves a and c at band b, with u the principle
utilities and P the final model's probabilities:

    log P(a) - log P(c) = [u(a) - u(c)]                      principles, = Σ_f w_f (x_a - x_c)_f
                        + [log P(a) - log P(c) - u(a) + u(c)]   lookahead

and between two bands the principle part splits by feature over (w_strong - w_weak).

Only numpy and python-chess are needed.
"""

from __future__ import annotations

import json
import math

import chess
import numpy as np

from ecp.features import material
from ecp.v3features import (OPENING_PLIES, V3_FEATURES, V3F_FEATURES, PopularityTables, popularity, position_features,
                            redefined_state_features)

BAND_EDGES = [1000, 1200, 1400, 1600, 1800, 2000, 2200]
BAND_LABELS = ["1000-1199", "1200-1399", "1400-1599", "1600-1799", "1800-1999", "2000-2199", "2200-2399"]
CELLS = ["opening", "middlegame (queens on)", "middlegame (queens off)", "endgame (queens on)",
         "rook endgame", "minor-piece endgame"]
DEPTH_LABELS = ["no lookahead", "1 move ahead", "2 moves ahead", "3 moves ahead"]

# How each principle reads in an explanation. "+" = the move has more of it (move features) or the
# position after the move has more of it (s_ features, own minus opponent).
PHRASES = {
    "m_is_capture": "is a capture",
    "m_is_check": "gives check",
    "m_is_recapture": "recaptures",
    "m_promotes": "promotes a pawn",
    "m_underpromotes": "underpromotes",
    "m_castles": "castles",
    "m_forfeits_castling": "gives up castling rights",
    "m_early_queen": "brings the queen out early",
    "m_retreat": "retreats a piece",
    "m_advance": "advances a piece",
    "m_center_pawn": "puts a pawn in the centre",
    "m_piece_knight": "moves a knight",
    "m_piece_bishop": "moves a bishop",
    "m_piece_rook": "moves a rook",
    "m_piece_queen": "moves the queen",
    "m_piece_king": "moves the king",
    "m_pins": "pins an enemy piece",
    "m_responds_last": "captures or attacks the piece the opponent just moved",
    "m_knight_rim": "puts a knight on the rim",
    "m_pop_band": "is popular at this rating in this opening",
    "m_pop_gap": "is favoured more by 2200+ players than by this rating",
    "s_material": "keeps more material",
    "s_swing": "leaves nothing for the opponent to win by capturing",
    "s_threat": "creates a threat",
    "s_mate_threat": "avoids allowing a mate in one",
    "s_mated": "delivers checkmate",
    "s_center_control": "controls the centre",
    "s_mobility": "gives your pieces more moves",
    "s_opp_mobility": "gives the opponent more moves",
    "s_king_shield": "keeps the king's pawn shield",
    "s_king_pressure": "puts pressure on the enemy king",
    "s_isolated": "leaves isolated pawns",
    "s_doubled": "leaves doubled pawns",
    "s_passed": "advances passed pawns",
    "s_undeveloped": "leaves minor pieces undeveloped",
    "s_rook_files": "puts rooks on open files",
    "s_king_centre_end": "centralises the king in the endgame",
    "s_king_centre_mid": "brings the king to the centre in the middlegame",
    "s_simplify": "trades pieces when ahead",
    "s_outposts": "places pieces on outposts",
    "s_bishop_pair": "keeps the bishop pair",
    "s_king_pawn_dist_end": "leaves your king farther from the pawns than the opponent's",
    "s_rook_seventh_active": "puts an active rook on the seventh rank",
    "s_king_engaged_end": "lets enemy pieces reach the king in the endgame",
}
assert set(PHRASES) == set(V3F_FEATURES)

# Comparative forms, read as "<move> ... than <other move>", for features that are not yes/no.
COMPARE = {
    "m_is_capture": "captures more", "m_is_check": "checks more", "m_is_recapture": "recaptures more",
    "m_promotes": "promotes more", "m_underpromotes": "underpromotes more", "m_castles": "castles more",
    "m_forfeits_castling": "gives up more castling rights", "m_early_queen": "brings the queen out earlier",
    "m_retreat": "retreats further", "m_advance": "moves a piece further forward",
    "m_center_pawn": "puts more pawns in the centre",
    "m_piece_knight": "moves a knight more", "m_piece_bishop": "moves a bishop more", "m_piece_rook": "moves a rook more",
    "m_piece_queen": "moves the queen more", "m_piece_king": "moves the king more", "m_pins": "pins more enemy pieces",
    "m_responds_last": "deals more directly with the piece the opponent just moved",
    "m_knight_rim": "puts a knight nearer the rim",
    "m_pop_band": "is a more common choice at this rating in this opening",
    "m_pop_gap": "is more of a 2200+ favourite, relative to this rating,",
    # position after the move; most are your side minus the opponent's, hence "better/worse off for"
    "s_material": "leaves you with more material", "s_swing": "leaves less for the opponent to win by capturing",
    "s_threat": "creates bigger threats", "s_mate_threat": "avoids allowing a mate in one", "s_mated": "delivers checkmate",
    "s_center_control": "controls the centre more", "s_mobility": "gives your pieces more moves",
    "s_opp_mobility": "gives the opponent more moves", "s_king_shield": "leaves you better off for pawn cover around the king",
    "s_king_pressure": "puts more pressure on the enemy king", "s_isolated": "leaves you worse off for isolated pawns",
    "s_doubled": "leaves you worse off for doubled pawns", "s_passed": "leaves you better off for passed pawns",
    "s_undeveloped": "leaves you further behind in development", "s_rook_files": "leaves you better off for rooks on open files",
    "s_king_centre_end": "leaves you better off for king centralisation",
    "s_king_centre_mid": "brings your king nearer the centre (relative to the opponent's)",
    "s_simplify": "trades down more while ahead",  # or "keeps more pieces on while behind": see _principle_terms
    "s_outposts": "leaves you better off for pieces on outposts", "s_bishop_pair": "leaves you better off for the bishop pair",
    "s_king_pawn_dist_end": "leaves your king farther from the pawns (relative to the opponent's)",
    "s_rook_seventh_active": "puts more active rooks on the seventh rank",
    "s_king_engaged_end": "lets the enemy attack more squares around your king",
}
assert set(COMPARE) == set(V3F_FEATURES)

# Yes/no features, read as "<move> ...; <other move> does not" (the move with the higher value first;
# for s_mate_threat that is 0 = does not allow a mate in one, against -1).
BINARY = {f for f in V3F_FEATURES if f.startswith("m_") and f not in ("m_advance", "m_pop_band", "m_pop_gap")}
BINARY |= {"s_mated", "s_mate_threat"}


class Model:
    def __init__(self, meta: dict, weights: np.ndarray, pop: dict | None):
        assert meta["features"] == list(V3F_FEATURES), "bundle features do not match ecp.v3features"
        self.W = weights.reshape(meta["shape"]).astype(np.float64)  # (S, bands, cells, F)
        # point predictions use the posterior mean over all draws (as the final evaluation); the
        # shipped subset of draws gives the explanation intervals
        self.Wm = np.asarray(meta["W_mean"], np.float64) if "W_mean" in meta else self.W.mean(axis=0)
        self.mean = np.asarray(meta["mean"], np.float64)
        self.std = np.asarray(meta["std"], np.float64)
        self.tau = np.asarray(meta["tau"], np.float64)
        self.beta = np.asarray(meta["beta"], np.float64)
        lr = np.asarray(meta["logit_rho"], np.float64)
        lr = np.c_[np.zeros(len(lr)), lr]
        self.lrho = lr - np.logaddexp.reduce(lr, axis=1, keepdims=True)
        self.max_depth = int(meta["max_depth"])
        self.meta = meta
        self.tables = None
        if pop is not None:
            counts = {}
            for pool, lines in pop["pools"].items():
                key = "strong" if pool == "strong" else int(pool)
                counts[key] = {prefix: dict(moves) for prefix, moves in lines.items()}
            self.tables = PopularityTables(counts)


MODEL: Model | None = None
SEARCH = None  # JS function (fen, evaluator index, max depth) -> JSON string
_CACHE: dict = {}


def init(meta_json: str, weights: bytes, pop_json: str = "") -> None:
    global MODEL
    MODEL = Model(json.loads(meta_json), np.frombuffer(weights, dtype="<f4"), json.loads(pop_json) if pop_json else None)


def set_popularity(pop_json: str) -> None:
    """Load the opening popularity counts (large; the demo loads them after start-up)."""
    m = _m()
    pop = json.loads(pop_json)
    counts = {}
    for pool, lines in pop["pools"].items():
        key = "strong" if pool == "strong" else int(pool)
        counts[key] = {prefix: dict(moves) for prefix, moves in lines.items()}
    m.tables = PopularityTables(counts)
    _CACHE.clear()  # features computed without popularity are stale


def set_search(fn) -> None:
    global SEARCH
    SEARCH = fn


def _m() -> Model:
    if MODEL is None:
        raise RuntimeError("call init() first")
    return MODEL


# --------------------------------------------------------------------------- position and features

class Position:
    """A position with the game so far (needed for the reactive and popularity features)."""

    def __init__(self, start_fen: str, history: list[str]):
        self.start = chess.Board(start_fen)
        self.board = self.start.copy()
        self.sans: list[str] = []
        self.last_cap: int | None = None
        self.last_move: chess.Move | None = None
        for u in history:
            m = chess.Move.from_uci(u)
            self.sans.append(self.board.san(m))
            self.last_cap = m.to_square if self.board.is_capture(m) else None
            self.last_move = m
            self.board.push(m)
        # popularity counts follow the game from the standard start; other starts are out of book
        self.in_book_possible = self.start.fen() == chess.STARTING_FEN
        self.moves = list(self.board.legal_moves)
        self._base: np.ndarray | None = None

    def cell(self) -> int:
        b = self.board
        npm = material(b, chess.WHITE, pawns=False) + material(b, chess.BLACK, pawns=False)
        queens = len(b.pieces(chess.QUEEN, chess.WHITE)) + len(b.pieces(chess.QUEEN, chess.BLACK))
        rooks = len(b.pieces(chess.ROOK, chess.WHITE)) + len(b.pieces(chess.ROOK, chess.BLACK))
        if npm <= 13:
            return 3 if queens else 4 if rooks else 5
        if b.fullmove_number <= 10:
            return 0
        return 1 if queens else 2

    def raw(self, band: int) -> np.ndarray:
        """V3F features (unstandardised) of every legal move for a mover of `band`."""
        b = self.board
        if self._base is None:
            moves, v3 = position_features(b, self.last_cap, self.last_move, None)
            assert moves == self.moves
            us = b.turn
            rows = []
            for m, f in zip(moves, v3):
                row = dict(zip(V3_FEATURES, f))
                b.push(m)
                row.update({f"s_{k}": v for k, v in redefined_state_features(b, us).items()})
                b.pop()
                row["m_pop_gap"] = 0.0
                rows.append([row[k] for k in V3F_FEATURES])
            self._base = np.asarray(rows, np.float64)
        X = self._base.copy()
        tables = _m().tables if self.in_book_possible else None
        pb, ps = popularity(tables, b, self.moves, self.sans, BAND_EDGES[band] + 100)
        X[:, V3F_FEATURES.index("m_pop_band")] = pb
        X[:, V3F_FEATURES.index("m_pop_gap")] = np.asarray(ps) - np.asarray(pb)
        return X


def _position(fen: str, history_json: str) -> Position:
    key = (fen, history_json)
    if key not in _CACHE:
        if len(_CACHE) > 64:
            _CACHE.clear()
        _CACHE[key] = {"pos": Position(fen, json.loads(history_json))}
    return _CACHE[key]["pos"]


def _search(pos: Position, band: int, cell: int) -> dict:
    key = (pos.board.fen(), band, cell)
    store = _CACHE.setdefault(("search",), {})
    if key not in store:
        if SEARCH is None:
            raise RuntimeError("no search function: call set_search() first")
        r = json.loads(SEARCH(pos.board.fen(), band * len(CELLS) + cell, _m().max_depth))
        assert r["moves"] == [m.uci() for m in pos.moves], "search move order differs from python-chess"
        store[key] = r
    return store[key]


def _softmin_deltas(r: dict, tau: float) -> np.ndarray:
    """(depths, moves) softmin_tau over each move's leaves minus v0 (0 when the game ends)."""
    v0 = np.asarray(r["v0"], np.float64)
    out = np.zeros((len(r["depths"]), len(v0)))
    for k, d in enumerate(r["depths"]):
        for j, vals in enumerate(d["vals"]):
            if vals:
                y = -np.asarray(vals, np.float64) / tau
                out[k, j] = -tau * (np.logaddexp.reduce(y) - math.log(len(vals))) - v0[j]
    return out


def _ls(v: np.ndarray) -> np.ndarray:
    return v - np.logaddexp.reduce(v)


class BandView:
    """The final model at one band for one position."""

    def __init__(self, pos: Position, band: int):
        m = _m()
        self.pos, self.band, self.cell = pos, band, pos.cell()
        self.raw = pos.raw(band)
        self.X = (self.raw - m.mean) / m.std
        self.u = self.X @ m.Wm[band, self.cell]
        self.r = _search(pos, band, self.cell)
        self.delta = _softmin_deltas(self.r, m.tau[band])  # (depths, moves)
        comps = [m.lrho[band, 0] + _ls(self.u)]
        comps += [m.lrho[band, k + 1] + _ls(self.u + m.beta[band] * self.delta[k]) for k in range(len(self.delta))]
        self.comps = np.stack(comps)  # (1 + depths, moves) log joint
        self.logp = np.logaddexp.reduce(self.comps, axis=0)
        self.p = np.exp(self.logp)
        self.p0 = np.exp(_ls(self.u))  # principles alone (the official v3f)

    def index(self, uci: str) -> int:
        return [m.uci() for m in self.pos.moves].index(uci)

    def line_san(self, j: int, depth: int) -> list[str]:
        """The move, then the line behind its lowest leaf at `depth` (the most dangerous reply and on)."""
        b = self.pos.board.copy()
        out = [b.san(self.pos.moves[j])]
        b.push(self.pos.moves[j])
        for u in self.r["depths"][depth - 1]["lines"][j]:
            mv = chess.Move.from_uci(u)
            if mv not in b.legal_moves:
                break
            out.append(b.san(mv))
            b.push(mv)
        return out

    def ends(self, j: int) -> str | None:
        """'mate' or 'draw' if the move ends the game (nothing to look ahead at), else None."""
        b = self.pos.board
        b.push(self.pos.moves[j])
        try:
            if b.is_checkmate():
                return "mate"
            if b.is_stalemate() or b.is_insufficient_material():
                return "draw"
            return None
        finally:
            b.pop()

    def pawns(self, v: float) -> float:
        """A value difference in pawn units of this band's material weight."""
        m = _m()
        i = V3F_FEATURES.index("s_material")
        w = m.Wm[self.band, self.cell, i] / m.std[i]
        return float(v / w) if abs(w) > 1e-9 else float("nan")


def _bv(fen: str, history_json: str, band: int) -> BandView:
    pos = _position(fen, history_json)
    store = _CACHE[(fen, history_json)]
    if band not in store:
        store[band] = BandView(pos, band)
    return store[band]


# --------------------------------------------------------------------------- explanations

PIECE_FEATURES = ["m_piece_knight", "m_piece_bishop", "m_piece_rook", "m_piece_queen", "m_piece_king"]
PIECE_NAMES = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook",
               chess.QUEEN: "queen", chess.KING: "king"}


def _principle_terms(view: BandView, a: int, c: int, W: np.ndarray, top: int) -> list[dict]:
    """Per-feature terms of Σ_f W_f (x_a - x_c)_f with 90% intervals over posterior draws W (S, F).

    The piece-type features are base rates (how often each kind of piece is moved, all else equal),
    not reasons, so they are merged into one "habit" term (summed per draw, so the terms still add up)."""
    dx = view.X[a] - view.X[c]
    contrib = W * dx
    pidx = [V3F_FEATURES.index(f) for f in PIECE_FEATURES]
    habit = contrib[:, pidx].sum(1)
    contrib = contrib.copy()
    contrib[:, pidx] = 0.0
    cols = np.c_[contrib, habit]  # last column = habit
    mean = cols.mean(0)
    lo, hi = np.percentile(cols, [5, 95], axis=0)
    board = view.pos.board
    out = []
    for i in np.argsort(-np.abs(mean))[:top]:
        if abs(mean[i]) < 0.01:
            break
        base = {"value": float(mean[i]), "lo": float(lo[i]), "hi": float(hi[i]), "credible": bool(lo[i] > 0 or hi[i] < 0)}
        if i == len(V3F_FEATURES):
            out.append({**base, "feature": "habit", "phrase": "", "compare": "", "binary": False, "x_a": 0.0, "x_c": 0.0,
                        "dw": 0.0,
                        "piece_a": PIECE_NAMES[board.piece_type_at(view.pos.moves[a].from_square)],
                        "piece_c": PIECE_NAMES[board.piece_type_at(view.pos.moves[c].from_square)]})
            continue
        f = V3F_FEATURES[i]
        compare = COMPARE[f]
        if f == "s_simplify" and material(board, board.turn) < material(board, not board.turn):
            compare = "keeps more pieces on while behind"  # the feature flips sign with the material balance
        out.append({**base, "feature": f, "phrase": PHRASES[f], "compare": compare, "binary": f in BINARY,
                    "x_a": float(view.raw[a, i]), "x_c": float(view.raw[c, i]), "dw": float(W[:, i].mean())})
    return out


def _lookahead(view: BandView, a: int, c: int) -> dict:
    """What each depth sees for a and c: the drop from the static value to the softmin over replies,
    in pawns, the line behind the worst reply, and how often this band looks that far."""
    m = _m()
    shares = np.exp(m.lrho[view.band])
    end_a, end_c = view.ends(a), view.ends(c)
    depths = []
    for k in range(len(view.delta)):
        depths.append({"depth": k + 1, "share": float(shares[k + 1]),
                       "drop_a": view.pawns(float(view.delta[k, a])), "drop_c": view.pawns(float(view.delta[k, c])),
                       "line_a": view.line_san(a, k + 1), "line_c": view.line_san(c, k + 1),
                       "end_a": end_a, "end_c": end_c})
    return {"share_none": float(shares[0]), "depths": depths}


def _move(view: BandView, j: int) -> dict:
    return {"uci": view.pos.moves[j].uci(), "san": view.pos.board.san(view.pos.moves[j]),
            "p": float(view.p[j]), "p0": float(view.p0[j]),
            "drop": [view.pawns(float(d)) for d in view.delta[:, j]]}


def _status(b: chess.Board) -> str:
    if b.is_checkmate():
        return "checkmate"
    if b.is_stalemate():
        return "stalemate"
    if b.is_insufficient_material() or b.can_claim_draw():
        return "draw"
    return "check" if b.is_check() else "normal"


def analyse(fen: str, history_json: str, bands_json: str, top: int = 12) -> str:
    """Move probabilities of the final model for each band in `bands_json`, best first."""
    pos = _position(fen, history_json)
    out = {"status": _status(pos.board), "cell": CELLS[pos.cell()], "bands": {}}
    if not pos.moves:
        return json.dumps(out)
    for band in json.loads(bands_json):
        v = _bv(fen, history_json, band)
        order = np.argsort(-v.p, kind="stable")
        out["bands"][str(band)] = {"moves": [_move(v, int(j)) for j in order[:top]], "n_moves": len(pos.moves)}
    return json.dumps(out)


def why(fen: str, history_json: str, band: int, a_uci: str, c_uci: str, top: int = 8) -> str:
    """Why band prefers the likelier of moves a and c to the other: principles (per feature) + lookahead (exact split)."""
    v = _bv(fen, history_json, band)
    a, c = v.index(a_uci), v.index(c_uci)
    if v.logp[a] < v.logp[c]:  # always explain from the preferred move's side
        a, c = c, a
    total = float(v.logp[a] - v.logp[c])
    principles = float(v.u[a] - v.u[c])
    return json.dumps({
        "band": band, "a": _move(v, a), "c": _move(v, c), "log_odds": total, "principles": principles,
        "lookahead": total - principles,
        "terms": _principle_terms(v, a, c, _m().W[:, band, v.cell], top),
        "look": _lookahead(v, a, c), "cell": CELLS[v.cell],
    })


def contrast(fen: str, history_json: str, weak: int, strong: int, top: int = 8) -> str:
    """Why the strong band's favourite differs from the weak band's (None if they agree)."""
    vw, vs = _bv(fen, history_json, weak), _bv(fen, history_json, strong)
    a, c = int(np.argmax(vs.p)), int(np.argmax(vw.p))
    out = {"weak": weak, "strong": strong, "agree": a == c, "top_weak": _move(vw, c), "top_strong": _move(vs, a)}
    if a == c:
        return json.dumps(out)
    m = _m()
    lw, ls_ = float(vw.logp[a] - vw.logp[c]), float(vs.logp[a] - vs.logp[c])
    pw, ps = float(vw.u[a] - vw.u[c]), float(vs.u[a] - vs.u[c])
    out.update({
        "p_a": [float(vw.p[a]), float(vs.p[a])], "p_c": [float(vw.p[c]), float(vs.p[c])],
        "log_odds": [lw, ls_], "principles": ps - pw, "lookahead": (ls_ - ps) - (lw - pw),
        "terms": _principle_terms(vs, a, c, m.W[:, strong, vs.cell] - m.W[:, weak, vw.cell], top),
        "look_weak": _lookahead(vw, a, c), "look_strong": _lookahead(vs, a, c),
    })
    return json.dumps(out)


def bot_move(fen: str, history_json: str, band: int, mode: str, seed: int) -> str:
    """A move for the bot: 'top' (most likely), 'top3' (one of the three most likely, in proportion
    to their probabilities; the demo's default) or 'sample' (from the full distribution)."""
    v = _bv(fen, history_json, band)
    p = v.p.copy()
    if mode == "top":
        j = int(np.argmax(p))
    else:
        if mode == "top3":
            keep = np.argsort(-p, kind="stable")[:3]
            mask = np.zeros_like(p, bool)
            mask[keep] = True
            p = np.where(mask, p, 0.0)
        j = int(np.random.default_rng(seed).choice(len(p), p=p / p.sum()))
    return json.dumps(_move(v, j))


def _book(pos: Position, band: int, j: int) -> dict | None:
    """How often players at `band` chose move j in this exact opening line (None if out of book)."""
    m = _m()
    if m.tables is None or not pos.in_book_possible or len(pos.sans) >= OPENING_PLIES:
        return None
    table = m.tables.counts.get(band, {}).get(" ".join(pos.sans))
    if not table:
        return None
    n = sum(table.values())
    san = pos.board.san(pos.moves[j])
    return {"games": int(n), "share": table.get(san, 0) / n}


def review(fen: str, history_json: str, played_uci: str, band_mover: int, band_ref: int) -> str:
    """A played move seen from two bands: the mover's (you, or the bot's own band) and a reference band
    (the coach, or again the bot's). Includes the reference band's favourite, opening-book shares, and
    an explanation at the reference band: played vs its favourite, or, if it is the favourite, vs the
    runner-up (so every move gets a why)."""
    vm, vr = _bv(fen, history_json, band_mover), _bv(fen, history_json, band_ref)
    j = vm.index(played_uci)
    order = np.argsort(-vr.p, kind="stable")
    top = int(order[0])
    other = top if top != j else (int(order[1]) if len(order) > 1 else None)
    out = {"played": _move(vm, j), "p_ref": float(vr.p[j]), "rank_ref": int((vr.p > vr.p[j]).sum()) + 1,
           "top_ref": _move(vr, top), "p_mover_top": float(vm.p[top]),
           "book_mover": _book(vm.pos, band_mover, j), "book_ref": _book(vr.pos, band_ref, j),
           "why": None}
    if other is not None:
        out["why"] = json.loads(why(fen, history_json, band_ref, played_uci, vr.pos.moves[other].uci(), top=8))
    return json.dumps(out)


def profile() -> str:
    """Per band: how often the model looks ahead and how far, and the bots' measured Elo."""
    m = _m()
    shares = np.exp(m.lrho)
    return json.dumps({"labels": BAND_LABELS, "depth_labels": DEPTH_LABELS, "shares": shares.round(4).tolist(),
                       "beta": m.beta.round(4).tolist(), "tau": m.tau.round(4).tolist(), "elo": m.meta.get("elo", {})})


def status(fen: str, history_json: str) -> str:
    pos = _position(fen, history_json)
    return json.dumps({"status": _status(pos.board), "cell": CELLS[pos.cell()]})
