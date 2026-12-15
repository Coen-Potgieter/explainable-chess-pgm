"""Stream Lichess PGN text and collect games that pass the study filters.

Games are split with a light text scanner instead of python-chess, because the filters only
need headers and scanning millions of games through a full parser is slow. Kept games
store their headers and raw movetext; positions are parsed later, at sampling time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import IO, Iterator

HEADER_RE = re.compile(r'^\[(\w+) "(.*)"\]$')

# 200-point bands from 1000 to 2400, as in Maia.
BAND_EDGES = list(range(1000, 2401, 200))  # 1000, 1200, ..., 2400
N_BANDS = len(BAND_EDGES) - 1


def rating_band(elo: int) -> int | None:
    """Return the band index 0..N_BANDS-1 for a rating, or None if out of range."""
    if elo < BAND_EDGES[0] or elo >= BAND_EDGES[-1]:
        return None
    return (elo - BAND_EDGES[0]) // 200


def band_label(band: int) -> str:
    return f"{BAND_EDGES[band]}-{BAND_EDGES[band + 1] - 1}"


@dataclass
class RawGame:
    headers: dict[str, str]
    movetext: str


def iter_raw_games(stream: IO[str]) -> Iterator[RawGame]:
    """Yield games from a PGN text stream (headers block, blank line, movetext)."""
    headers: dict[str, str] = {}
    moves: list[str] = []
    in_moves = False
    for line in stream:
        line = line.rstrip("\n")
        if line.startswith("["):
            if in_moves:  # a new game starts
                yield RawGame(headers, " ".join(moves))
                headers, moves, in_moves = {}, [], False
            m = HEADER_RE.match(line)
            if m:
                headers[m.group(1)] = m.group(2)
        elif line.strip():
            in_moves = True
            moves.append(line)
    if headers:
        yield RawGame(headers, " ".join(moves))


def passes_filters(g: RawGame, min_plies: int = 20) -> int | None:
    """Return the game's rating band if it passes all study filters, else None.

    Filters: rated rapid or classical, both players in the same band, normal termination
    or time forfeit (not abandoned), at least `min_plies` plies, clock data present.
    """
    h = g.headers
    event = h.get("Event", "")
    if not event.startswith("Rated") or not ("Rapid" in event or "Classical" in event):
        return None
    if h.get("Termination") not in ("Normal", "Time forfeit"):
        return None
    if h.get("Result") not in ("1-0", "0-1", "1/2-1/2"):
        return None
    try:
        we, be = int(h["WhiteElo"]), int(h["BlackElo"])
    except (KeyError, ValueError):
        return None
    bw, bb = rating_band(we), rating_band(be)
    if bw is None or bw != bb:
        return None
    if "%clk" not in g.movetext:
        return None
    # Count plies cheaply: each ply carries exactly one clock comment.
    if g.movetext.count("%clk") < min_plies:
        return None
    return bw
