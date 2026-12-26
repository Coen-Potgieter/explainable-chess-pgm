//! Variant B search, ported from src/ecp/search.py (`resolve_pv`) and src/ecp/search_b.py
//! (`searched_moves`, `leaf_value`, `b_values`). Same move orders and tie-breaks.

use crate::board::*;
use crate::features::*;

pub const MATE: f64 = 100.0;
pub const INF: f64 = 1e9;

/// Frozen weights for one (band, phase cell): V = Σ scale·(φ̃ − mean), habit = Σ scale·(ψ − mean).
#[derive(Clone, Debug)]
pub struct Evaluator {
    pub phi_mean: [f64; N_PHI],
    pub phi_scale: [f64; N_PHI],
    pub psi_mean: [f64; N_PSI],
    pub psi_scale: [f64; N_PSI],
}

impl Evaluator {
    pub fn value(&self, raw: &[f64; N_PHI]) -> f64 {
        let mut s = 0.0;
        for i in 0..N_PHI {
            s += self.phi_scale[i] * (raw[i] - self.phi_mean[i]);
        }
        s
    }
    pub fn habit(&self, raw: &[f64; N_PSI]) -> f64 {
        let mut s = 0.0;
        for i in 0..N_PSI {
            s += self.psi_scale[i] * (raw[i] - self.psi_mean[i]);
        }
        s
    }
}

#[inline]
fn piece_value(pt: u8) -> i32 {
    match pt {
        PAWN => 1,
        KNIGHT => 3,
        BISHOP => 3,
        ROOK => 5,
        QUEEN => 9,
        _ => 0, // KING and empty
    }
}

/// search.material_leaf: material for the side to move (king = 0).
pub fn material_leaf(b: &Board) -> f64 {
    let us = b.turn;
    let mut s = 0i32;
    for pt in [PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING] {
        s += piece_value(pt)
            * (b.pieces_mask(pt, us).count_ones() as i32 - b.pieces_mask(pt, 1 - us).count_ones() as i32);
    }
    s as f64
}

fn victim_value(b: &Board, m: Move) -> i32 {
    if b.is_en_passant(m) {
        return 1;
    }
    piece_value(b.piece_type_at(m.to))
}

/// search.resolve_pv: lean material quiescence; returns (value for the side to move, best line).
pub fn resolve_pv(b: &Board, mut alpha: f64, beta: f64, qdepth: u32, max_q: u32, max_check_q: u32) -> (f64, Vec<Move>) {
    let mut best;
    let mut line: Vec<Move> = Vec::new();
    let moves: Vec<Move>;
    if qdepth < max_check_q && b.is_check() {
        moves = b.legal_moves();
        if moves.is_empty() {
            return (-MATE, Vec::new());
        }
        best = -INF;
    } else {
        best = material_leaf(b);
        if best >= beta || qdepth >= max_q {
            return (best, Vec::new());
        }
        alpha = alpha.max(best);
        let mut ms = b.legal_captures();
        let rank = if b.turn == WHITE { rank_bb(6) } else { rank_bb(1) };
        let pawns7 = b.pieces_mask(PAWN, b.turn) & rank;
        if pawns7 != 0 {
            let mut p = Vec::new();
            b.legal_moves_masked(pawns7, BB_ALL, &mut p);
            for m in p {
                if m.promo != 0 && !b.is_capture(m) {
                    ms.push(m);
                }
            }
        }
        // Python's sort is stable; so is Vec::sort_by_key.
        ms.sort_by_key(|&m| -(victim_value(b, m) + if m.promo != 0 { piece_value(m.promo) } else { 0 }));
        moves = ms;
    }
    for m in moves {
        let nb = b.push(Some(m));
        let (v, sub) = resolve_pv(&nb, -beta, -alpha, qdepth + 1, max_q, max_check_q);
        let v = -v;
        if v > best {
            best = v;
            line.clear();
            line.push(m);
            line.extend(sub);
        }
        if v > alpha {
            alpha = v;
        }
        if alpha >= beta {
            break;
        }
    }
    (best, line)
}

/// The resolved line's end position (search.quiesce_line + pushes).
pub fn resolved(b: &Board) -> Board {
    let (_, line) = resolve_pv(b, -INF, INF, 0, 6, 2);
    let mut x = *b;
    for m in line {
        x = x.push(Some(m));
    }
    x
}

/// search_b.leaf_value
pub fn leaf_value(b: &Board, ev: &Evaluator, us: usize, rb: f64) -> f64 {
    ev.value(&phi_tilde(&resolved(b), us, rb))
}

/// numpy's default argsort (introsort, `aquicksort_` in numpy/_core/src/npysort/quicksort.cpp),
/// ported so that ties among quiet moves are broken exactly as `np.argsort(util)` does.
pub fn np_argsort(v: &[f64]) -> Vec<usize> {
    let n = v.len();
    let mut t: Vec<usize> = (0..n).collect();
    if n < 2 {
        return t;
    }
    let less = |a: f64, b: f64| a < b;
    let (mut pl, mut pr) = (0usize, n - 1);
    let mut stack: Vec<usize> = Vec::new();
    let mut depth: Vec<i64> = Vec::new();
    let mut cdepth: i64 = ((usize::BITS - 1 - n.leading_zeros()) as i64) * 2;
    loop {
        if cdepth < 0 {
            // numpy falls back to heapsort here; unreachable for the move counts we sort.
            t[pl..=pr].sort_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap());
        } else {
            while pr - pl > 15 {
                let pm = pl + ((pr - pl) >> 1);
                if less(v[t[pm]], v[t[pl]]) {
                    t.swap(pm, pl);
                }
                if less(v[t[pr]], v[t[pm]]) {
                    t.swap(pr, pm);
                }
                if less(v[t[pm]], v[t[pl]]) {
                    t.swap(pm, pl);
                }
                let vp = v[t[pm]];
                let mut pi = pl;
                let mut pj = pr - 1;
                t.swap(pm, pj);
                loop {
                    pi += 1;
                    while less(v[t[pi]], vp) {
                        pi += 1;
                    }
                    pj -= 1;
                    while less(vp, v[t[pj]]) {
                        pj -= 1;
                    }
                    if pi >= pj {
                        break;
                    }
                    t.swap(pi, pj);
                }
                let pk = pr - 1;
                t.swap(pi, pk);
                if pi - pl < pr - pi {
                    stack.push(pi + 1);
                    stack.push(pr);
                    pr = pi - 1;
                } else {
                    stack.push(pl);
                    stack.push(pi - 1);
                    pl = pi + 1;
                }
                cdepth -= 1;
                depth.push(cdepth);
            }
            for i in (pl + 1)..=pr {
                let vi = t[i];
                let vv = v[vi];
                let mut j = i;
                while j > pl && less(vv, v[t[j - 1]]) {
                    t[j] = t[j - 1];
                    j -= 1;
                }
                t[j] = vi;
            }
        }
        match (stack.pop(), stack.pop()) {
            (Some(r), Some(l)) => {
                pr = r;
                pl = l;
                cdepth = depth.pop().unwrap();
            }
            _ => break,
        }
    }
    t
}

/// search_b.searched_moves: all legal moves (k None) or forcing moves + the k quiet moves with
/// the highest habit utility (ties as `np.argsort(util)[::-1][:k]`).
pub fn searched_moves(b: &Board, legal: &[Move], ev: &Evaluator, k: Option<usize>, last_cap: Option<u8>) -> Vec<Move> {
    let k = match k {
        None => return legal.to_vec(),
        Some(k) => k,
    };
    let mut forcing = Vec::new();
    let mut quiet = Vec::new();
    for &m in legal {
        if b.is_capture(m) || m.promo != 0 || b.gives_check(m) {
            forcing.push(m);
        } else {
            quiet.push(m);
        }
    }
    if quiet.len() > k {
        let util: Vec<f64> = quiet.iter().map(|&m| ev.habit(&move_features(b, m, last_cap))).collect();
        let order = np_argsort(&util);
        let picked: Vec<Move> = order.iter().rev().take(k).map(|&i| quiet[i]).collect();
        quiet = picked;
    }
    forcing.extend(quiet);
    forcing
}

#[inline]
fn cap_sq(b: &Board, m: Move) -> Option<u8> {
    if b.is_capture(m) {
        Some(m.to)
    } else {
        None
    }
}

/// search_b.b_values: (root moves, v0 per move, leaf values per move) for depth 1 or 2.
pub fn b_values(b: &Board, ev: &Evaluator, depth: u32, k: Option<usize>) -> (Vec<Move>, Vec<f64>, Vec<Vec<f64>>) {
    let us = b.turn;
    let rb = root_balance(b);
    let roots = b.legal_moves();
    let mut v0s = Vec::with_capacity(roots.len());
    let mut leaves = Vec::with_capacity(roots.len());
    for &a in &roots {
        let ca = cap_sq(b, a);
        let ba = b.push(Some(a));
        v0s.push(ev.value(&phi_tilde(&ba, us, rb)));
        let mut vals = Vec::new();
        let la = ba.legal_moves();
        if !ba.is_game_over_with(la.len()) {
            for r in searched_moves(&ba, &la, ev, k, ca) {
                let cr = cap_sq(&ba, r);
                let br = ba.push(Some(r));
                let lr = br.legal_moves();
                if depth == 1 {
                    vals.push(leaf_value(&br, ev, us, rb));
                } else if br.is_game_over_with(lr.len()) {
                    vals.push(ev.value(&phi_tilde(&br, us, rb)));
                } else {
                    let mut best = f64::NEG_INFINITY;
                    for f in searched_moves(&br, &lr, ev, k, cr) {
                        best = best.max(leaf_value(&br.push(Some(f)), ev, us, rb));
                    }
                    vals.push(best);
                }
            }
        }
        leaves.push(vals);
    }
    (roots, v0s, leaves)
}

/// search_b.b_leaf_phi: (root moves, leaf φ̃ per root move) for the joint fit (design §3.9).
/// Depth 2: the leaf of each reply is the follow-up with the highest value under `ev`
/// (the first on ties, as `b_values`' max).
pub fn b_leaf_phi(b: &Board, ev: &Evaluator, depth: u32, k: Option<usize>) -> (Vec<Move>, Vec<Vec<[f64; N_PHI]>>) {
    let us = b.turn;
    let rb = root_balance(b);
    let roots = b.legal_moves();
    let mut leaves = Vec::with_capacity(roots.len());
    for &a in &roots {
        let ca = cap_sq(b, a);
        let ba = b.push(Some(a));
        let mut feats = Vec::new();
        let la = ba.legal_moves();
        if !ba.is_game_over_with(la.len()) {
            for r in searched_moves(&ba, &la, ev, k, ca) {
                let cr = cap_sq(&ba, r);
                let br = ba.push(Some(r));
                let lr = br.legal_moves();
                if depth == 1 {
                    feats.push(phi_tilde(&resolved(&br), us, rb));
                } else if br.is_game_over_with(lr.len()) {
                    feats.push(phi_tilde(&br, us, rb));
                } else {
                    let mut best = f64::NEG_INFINITY;
                    let mut best_f = [0.0; N_PHI];
                    for f in searched_moves(&br, &lr, ev, k, cr) {
                        let x = phi_tilde(&resolved(&br.push(Some(f))), us, rb);
                        let v = ev.value(&x);
                        if v > best {
                            best = v;
                            best_f = x;
                        }
                    }
                    feats.push(best_f);
                }
            }
        }
        leaves.push(feats);
    }
    (roots, leaves)
}

/// Ranking of quiet moves in a selection (design §3.10).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rank {
    Habit,
    Policy,
    Value,
    Danger,
}

/// Move selection at a node (design §3.10): k None = full width; reduce (replies only) keeps the
/// unselected replies with their depth-1 value, plus the searched replies' mean (depth 2 −
/// depth 1) if calibrate.
#[derive(Clone, Copy, Debug)]
pub struct Sel {
    pub k: Option<usize>,
    pub rank: Rank,
    pub reduce: bool,
    pub calibrate: bool,
}

/// search_b.select_moves: (searched, rest), rest = the unselected quiet moves in legal order.
/// `root` = (root mover, root balance), used by Danger.
pub fn select_moves(b: &Board, legal: &[Move], ev: &Evaluator, sel: &Sel, last_cap: Option<u8>,
                    root: (usize, f64)) -> (Vec<Move>, Vec<Move>) {
    select_moves_cached(b, legal, ev, sel, last_cap, root, None)
}

/// select_moves, recording the depth-1 values computed for the danger ranking in `cache`.
fn select_moves_cached(b: &Board, legal: &[Move], ev: &Evaluator, sel: &Sel, last_cap: Option<u8>,
                       root: (usize, f64), mut cache: Option<&mut Vec<(Move, f64)>>) -> (Vec<Move>, Vec<Move>) {
    let k = match sel.k {
        None => return (legal.to_vec(), Vec::new()),
        Some(k) => k,
    };
    let mut forcing = Vec::new();
    let mut quiet = Vec::new();
    for &m in legal {
        if b.is_capture(m) || m.promo != 0 || b.gives_check(m) {
            forcing.push(m);
        } else {
            quiet.push(m);
        }
    }
    if quiet.len() <= k {
        forcing.extend(quiet);
        return (forcing, Vec::new());
    }
    let mut util: Vec<f64> = match sel.rank {
        Rank::Habit | Rank::Policy => quiet.iter().map(|&m| ev.habit(&move_features(b, m, last_cap))).collect(),
        _ => vec![0.0; quiet.len()],
    };
    match sel.rank {
        Rank::Policy | Rank::Value => {
            let me = b.turn;
            let rb = root_balance(b);
            for (i, &m) in quiet.iter().enumerate() {
                util[i] += ev.value(&phi_tilde(&b.push(Some(m)), me, rb));
            }
        }
        Rank::Danger => {
            for (i, &m) in quiet.iter().enumerate() {
                let v = leaf_value(&b.push(Some(m)), ev, root.0, root.1);
                util[i] = -v;
                if let Some(c) = cache.as_deref_mut() {
                    c.push((m, v));
                }
            }
        }
        Rank::Habit => {}
    }
    let order = np_argsort(&util);
    let mut picked = vec![false; quiet.len()];
    for &i in order.iter().rev().take(k) {
        forcing.push(quiet[i]);
        picked[i] = true;
    }
    let rest = quiet.iter().zip(picked).filter(|(_, p)| !p).map(|(&m, _)| m).collect();
    (forcing, rest)
}

fn q_us(b: &Board, ev: &Evaluator, d: u32, us: usize, rb: f64, reply: &Sel, follow: &Sel, last_cap: Option<u8>) -> f64 {
    if d == 0 {
        return leaf_value(b, ev, us, rb);
    }
    let legal = b.legal_moves();
    if b.is_game_over_with(legal.len()) {
        return ev.value(&phi_tilde(b, us, rb));
    }
    let mut best = f64::NEG_INFINITY;
    for f in select_moves(b, &legal, ev, follow, last_cap, (us, rb)).0 {
        let cf = cap_sq(b, f);
        best = best.max(q_opp(&b.push(Some(f)), ev, d - 1, us, rb, reply, follow, cf));
    }
    best
}

fn q_opp(b: &Board, ev: &Evaluator, d: u32, us: usize, rb: f64, reply: &Sel, follow: &Sel, last_cap: Option<u8>) -> f64 {
    if d == 0 {
        return leaf_value(b, ev, us, rb);
    }
    let legal = b.legal_moves();
    if b.is_game_over_with(legal.len()) {
        return ev.value(&phi_tilde(b, us, rb));
    }
    reply_values(b, &legal, ev, d, us, rb, reply, follow, last_cap).into_iter().fold(f64::INFINITY, f64::min)
}

/// search_b._reply_values: the opponent's replies at `b`, searched then reduced (design §3.11).
fn reply_values(b: &Board, legal: &[Move], ev: &Evaluator, d: u32, us: usize, rb: f64, reply: &Sel, follow: &Sel,
                last_cap: Option<u8>) -> Vec<f64> {
    let mut cache: Vec<(Move, f64)> = Vec::new();
    let (searched, rest) = select_moves_cached(b, legal, ev, reply, last_cap, (us, rb), Some(&mut cache));
    let d1 = |nb: &Board, m: Move| -> f64 {
        match cache.iter().find(|(c, _)| *c == m) {
            Some(&(_, v)) => v,
            None => leaf_value(nb, ev, us, rb),
        }
    };
    let mut vals: Vec<f64> = Vec::with_capacity(searched.len() + rest.len());
    let mut diff = 0.0;
    let calib = reply.calibrate && !rest.is_empty();
    for &r in &searched {
        let cr = cap_sq(b, r);
        let br = b.push(Some(r));
        let v = q_us(&br, ev, d - 1, us, rb, reply, follow, cr);
        vals.push(v);
        if calib {
            diff += v - d1(&br, r);
        }
    }
    if reply.reduce {
        let shift = if calib { diff / searched.len() as f64 } else { 0.0 };
        for r in rest {
            vals.push(d1(&b.push(Some(r)), r) + shift);
        }
    }
    vals
}

/// search_b.b_values_sel: separate selections for replies and follow-ups, any depth (§3.10, §3.11).
pub fn b_values_sel(b: &Board, ev: &Evaluator, depth: u32, reply: &Sel, follow: &Sel) -> (Vec<Move>, Vec<f64>, Vec<Vec<f64>>) {
    let us = b.turn;
    let rb = root_balance(b);
    let roots = b.legal_moves();
    let mut v0s = Vec::with_capacity(roots.len());
    let mut leaves = Vec::with_capacity(roots.len());
    for &a in &roots {
        let ca = cap_sq(b, a);
        let ba = b.push(Some(a));
        v0s.push(ev.value(&phi_tilde(&ba, us, rb)));
        let la = ba.legal_moves();
        if ba.is_game_over_with(la.len()) {
            leaves.push(Vec::new());
        } else {
            leaves.push(reply_values(&ba, &la, ev, depth, us, rb, reply, follow, ca));
        }
    }
    (roots, v0s, leaves)
}

/// q_us with the line that realises the value: the follow-ups chosen, then the leaf's resolved
/// captures (resolve_pv). Values are exactly q_us's; ties keep the first move, as max does.
fn q_us_line(b: &Board, ev: &Evaluator, d: u32, us: usize, rb: f64, reply: &Sel, follow: &Sel, last_cap: Option<u8>) -> (f64, Vec<Move>) {
    if d == 0 {
        return (leaf_value(b, ev, us, rb), resolve_pv(b, -INF, INF, 0, 6, 2).1);
    }
    let legal = b.legal_moves();
    if b.is_game_over_with(legal.len()) {
        return (ev.value(&phi_tilde(b, us, rb)), Vec::new());
    }
    let mut best = (f64::NEG_INFINITY, Vec::new());
    for f in select_moves(b, &legal, ev, follow, last_cap, (us, rb)).0 {
        let cf = cap_sq(b, f);
        let (v, sub) = q_opp_line(&b.push(Some(f)), ev, d - 1, us, rb, reply, follow, cf);
        if v > best.0 {
            let mut line = vec![f];
            line.extend(sub);
            best = (v, line);
        }
    }
    best
}

fn q_opp_line(b: &Board, ev: &Evaluator, d: u32, us: usize, rb: f64, reply: &Sel, follow: &Sel, last_cap: Option<u8>) -> (f64, Vec<Move>) {
    if d == 0 {
        return (leaf_value(b, ev, us, rb), resolve_pv(b, -INF, INF, 0, 6, 2).1);
    }
    let legal = b.legal_moves();
    if b.is_game_over_with(legal.len()) {
        return (ev.value(&phi_tilde(b, us, rb)), Vec::new());
    }
    let mut best = (f64::INFINITY, Vec::new());
    for (v, line) in reply_lines(b, &legal, ev, d, us, rb, reply, follow, last_cap) {
        if v < best.0 {
            best = (v, line);
        }
    }
    best
}

/// reply_values with each reply's line (reply, then its continuation).
fn reply_lines(b: &Board, legal: &[Move], ev: &Evaluator, d: u32, us: usize, rb: f64, reply: &Sel, follow: &Sel,
               last_cap: Option<u8>) -> Vec<(f64, Vec<Move>)> {
    let mut cache: Vec<(Move, f64)> = Vec::new();
    let (searched, rest) = select_moves_cached(b, legal, ev, reply, last_cap, (us, rb), Some(&mut cache));
    let d1 = |nb: &Board, m: Move| -> f64 {
        match cache.iter().find(|(c, _)| *c == m) {
            Some(&(_, v)) => v,
            None => leaf_value(nb, ev, us, rb),
        }
    };
    let mut out: Vec<(f64, Vec<Move>)> = Vec::with_capacity(searched.len() + rest.len());
    let mut diff = 0.0;
    let calib = reply.calibrate && !rest.is_empty();
    for &r in &searched {
        let cr = cap_sq(b, r);
        let br = b.push(Some(r));
        let (v, sub) = q_us_line(&br, ev, d - 1, us, rb, reply, follow, cr);
        if calib {
            diff += v - d1(&br, r);
        }
        let mut line = vec![r];
        line.extend(sub);
        out.push((v, line));
    }
    if reply.reduce {
        let shift = if calib { diff / searched.len() as f64 } else { 0.0 };
        for r in rest {
            let br = b.push(Some(r));
            let mut line = vec![r];
            line.extend(resolve_pv(&br, -INF, INF, 0, 6, 2).1);
            out.push((d1(&br, r) + shift, line));
        }
    }
    out
}

/// b_values_sel plus, per root move, the line behind its lowest leaf (the opponent's most dangerous
/// reply and what follows): used by the demo's explanations. Values equal b_values_sel's.
pub fn b_lines_sel(b: &Board, ev: &Evaluator, depth: u32, reply: &Sel, follow: &Sel)
                   -> (Vec<Move>, Vec<f64>, Vec<Vec<f64>>, Vec<Vec<Move>>) {
    let us = b.turn;
    let rb = root_balance(b);
    let roots = b.legal_moves();
    let (mut v0s, mut leaves, mut lines) = (Vec::new(), Vec::new(), Vec::new());
    for &a in &roots {
        let ca = cap_sq(b, a);
        let ba = b.push(Some(a));
        v0s.push(ev.value(&phi_tilde(&ba, us, rb)));
        let la = ba.legal_moves();
        if ba.is_game_over_with(la.len()) {
            leaves.push(Vec::new());
            lines.push(Vec::new());
            continue;
        }
        let rl = reply_lines(&ba, &la, ev, depth, us, rb, reply, follow, ca);
        let mut worst: Option<usize> = None;
        for (i, (v, _)) in rl.iter().enumerate() {
            if worst.map_or(true, |w| *v < rl[w].0) {
                worst = Some(i);
            }
        }
        lines.push(worst.map(|w| rl[w].1.clone()).unwrap_or_default());
        leaves.push(rl.into_iter().map(|(v, _)| v).collect());
    }
    (roots, v0s, leaves, lines)
}

/// Children of `b` in alpha-beta order (design §3.12). Ordering never changes values, only speed.
/// `d` = depth left at `b`; nodes with `d >= order_min_d` sort by static V after the move (root
/// mover's side; descending at our nodes, ascending at the opponent's), the others put captures
/// and promotions first by victim value (stable, legal order otherwise).
fn ab_children(b: &Board, legal: &[Move], ev: &Evaluator, d: u32, us: usize, rb: f64, order_min_d: u32) -> Vec<Board> {
    if d >= order_min_d {
        let sign = if b.turn == us { -1.0 } else { 1.0 };
        let mut kids: Vec<(f64, Board)> = legal
            .iter()
            .map(|&m| {
                let nb = b.push(Some(m));
                (sign * ev.value(&phi_tilde(&nb, us, rb)), nb)
            })
            .collect();
        kids.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
        kids.into_iter().map(|(_, nb)| nb).collect()
    } else {
        let mut kids: Vec<(i32, Board)> = legal
            .iter()
            .map(|&m| {
                let s = if b.is_capture(m) || m.promo != 0 {
                    -(victim_value(b, m) + if m.promo != 0 { piece_value(m.promo) } else { 0 }) - 1
                } else {
                    0
                };
                (s, b.push(Some(m)))
            })
            .collect();
        kids.sort_by_key(|x| x.0);
        kids.into_iter().map(|(_, nb)| nb).collect()
    }
}

/// Q_us / Q_opp of §3.11 with full-width selections, by fail-soft alpha-beta (§3.12). Called with
/// (−∞, ∞) it returns exactly the plain recursion's value.
fn ab(b: &Board, ev: &Evaluator, d: u32, us: usize, rb: f64, mut alpha: f64, mut beta: f64, order_min_d: u32) -> f64 {
    if d == 0 {
        return leaf_value(b, ev, us, rb);
    }
    let legal = b.legal_moves();
    if b.is_game_over_with(legal.len()) {
        return ev.value(&phi_tilde(b, us, rb));
    }
    let maxing = b.turn == us;
    let mut best = if maxing { f64::NEG_INFINITY } else { f64::INFINITY };
    for nb in ab_children(b, &legal, ev, d, us, rb, order_min_d) {
        let v = ab(&nb, ev, d - 1, us, rb, alpha, beta, order_min_d);
        if maxing {
            best = best.max(v);
            alpha = alpha.max(best);
        } else {
            best = best.min(v);
            beta = beta.min(best);
        }
        if alpha >= beta {
            break;
        }
    }
    best
}

/// b_values_sel with full-width selections, computed by alpha-beta below the first opponent
/// reply (design §3.12). Root moves run in parallel (rayon); output order is legal order.
pub fn b_values_ab(b: &Board, ev: &Evaluator, depth: u32, order_min_d: u32) -> (Vec<Move>, Vec<f64>, Vec<Vec<f64>>) {
    #[cfg(feature = "parallel")]
    use rayon::prelude::*;
    let us = b.turn;
    let rb = root_balance(b);
    let roots = b.legal_moves();
    #[cfg(feature = "parallel")]
    let it = roots.par_iter();
    #[cfg(not(feature = "parallel"))]
    let it = roots.iter();
    let per: Vec<(f64, Vec<f64>)> = it
        .map(|&a| {
            let ba = b.push(Some(a));
            let v0 = ev.value(&phi_tilde(&ba, us, rb));
            let la = ba.legal_moves();
            if ba.is_game_over_with(la.len()) {
                return (v0, Vec::new());
            }
            let vals = la
                .iter()
                .map(|&r| ab(&ba.push(Some(r)), ev, depth - 1, us, rb, f64::NEG_INFINITY, f64::INFINITY, order_min_d))
                .collect();
            (v0, vals)
        })
        .collect();
    let (v0s, leaves) = per.into_iter().unzip();
    (roots, v0s, leaves)
}
