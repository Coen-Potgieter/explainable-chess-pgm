//! Leaf features φ̃ (the v3f position features without swing, threat and mate_threat) and the
//! move habits ψ (lookahead.MOVE_FEATURES), ported from src/ecp/{features,lookahead,v3features}.py.
//! Same definitions and the same summation order, so values match the Python ones exactly or to
//! the last bit of floating point.

use crate::board::*;

/// φ̃ in this order. Python maps its evaluator's names onto it (`ecp_core.PHI`).
pub const PHI: [&str; 20] = [
    "s_material",
    "s_mated",
    "s_center_control",
    "s_mobility",
    "s_opp_mobility",
    "s_king_shield",
    "s_king_pressure",
    "s_isolated",
    "s_doubled",
    "s_passed",
    "s_undeveloped",
    "s_rook_files",
    "s_king_centre_end",
    "s_king_centre_mid",
    "s_simplify",
    "s_outposts",
    "s_bishop_pair",
    "s_king_pawn_dist_end",
    "s_rook_seventh_active",
    "s_king_engaged_end",
];
pub const N_PHI: usize = 20;

/// lookahead.MOVE_FEATURES, in order.
pub const PSI: [&str; 16] = [
    "m_is_capture",
    "m_is_check",
    "m_is_recapture",
    "m_promotes",
    "m_underpromotes",
    "m_castles",
    "m_forfeits_castling",
    "m_early_queen",
    "m_retreat",
    "m_advance",
    "m_center_pawn",
    "m_piece_knight",
    "m_piece_bishop",
    "m_piece_rook",
    "m_piece_queen",
    "m_piece_king",
];
pub const N_PSI: usize = 16;

const CENTER: [u8; 4] = [27, 28, 35, 36]; // d4 e4 d5 e5
const START_MINORS: [[u8; 4]; 2] = [[57, 62, 58, 61], [1, 6, 2, 5]]; // [BLACK, WHITE]: b g c f

#[inline]
fn val(pt: u8) -> i32 {
    match pt {
        PAWN => 1,
        KNIGHT => 3,
        BISHOP => 3,
        ROOK => 5,
        QUEEN => 9,
        KING => 100,
        _ => 0,
    }
}

pub fn material(b: &Board, col: usize, pawns: bool) -> i32 {
    let types: &[u8] = if pawns { &[PAWN, KNIGHT, BISHOP, ROOK, QUEEN] } else { &[KNIGHT, BISHOP, ROOK, QUEEN] };
    types.iter().map(|&pt| val(pt) * b.pieces_mask(pt, col).count_ones() as i32).sum()
}

/// lookahead.root_balance: capped material lead of the side to move, in [-1, 1].
pub fn root_balance(b: &Board) -> f64 {
    let us = b.turn;
    let d = material(b, us, true) - material(b, 1 - us, true);
    d.clamp(-5, 5) as f64 / 5.0
}

#[inline]
fn relative_rank(sq: u8, col: usize) -> i32 {
    let r = sq_rank(sq) as i32;
    if col == WHITE {
        r
    } else {
        7 - r
    }
}

fn attacks_on_zone(b: &Board, attacker: usize, king_col: usize) -> i32 {
    let ksq = match b.king(king_col) {
        Some(k) => k,
        None => return 0,
    };
    let zone = tables().king[ksq as usize] | bb(ksq);
    scan_forward(zone).map(|s| b.attackers_mask(attacker, s).count_ones() as i32).sum()
}

fn pawn_shield(b: &Board, col: usize) -> i32 {
    let ksq = match b.king(col) {
        Some(k) => k,
        None => return 0,
    };
    if relative_rank(ksq, col) > 1 {
        return 0;
    }
    let f = sq_file(ksq) as i32;
    let step = if col == WHITE { 1 } else { -1 };
    let mut n = 0;
    for df in [-1, 0, 1] {
        let ff = f + df;
        if !(0..=7).contains(&ff) {
            continue;
        }
        for dr in [1, 2] {
            let rr = sq_rank(ksq) as i32 + step * dr;
            if (0..=7).contains(&rr) {
                let s = (rr * 8 + ff) as u8;
                if b.pawns & b.occ_co[col] & bb(s) != 0 {
                    n += 1;
                }
            }
        }
    }
    n
}

fn is_passed(b: &Board, sq: u8, col: usize) -> bool {
    let (f, r) = (sq_file(sq) as i32, sq_rank(sq) as i32);
    let enemy = b.pieces_mask(PAWN, 1 - col);
    for ff in [f - 1, f, f + 1] {
        if !(0..=7).contains(&ff) {
            continue;
        }
        for s in scan_forward(enemy & file_bb(ff as u8)) {
            let rr = sq_rank(s) as i32;
            if (col == WHITE && rr > r) || (col == BLACK && rr < r) {
                return false;
            }
        }
    }
    true
}

fn pawn_structure(b: &Board, col: usize) -> (i32, i32) {
    let p = b.pieces_mask(PAWN, col);
    let files: Vec<i32> = (0..8).map(|f| (p & file_bb(f)).count_ones() as i32).collect();
    let mut isolated = 0;
    let mut doubled = 0;
    for f in 0..8 {
        let n = files[f];
        if n > 0 && (f == 0 || files[f - 1] == 0) && (f == 7 || files[f + 1] == 0) {
            isolated += n;
        }
        if n > 1 {
            doubled += n - 1;
        }
    }
    (isolated, doubled)
}

fn passed_score(b: &Board, col: usize) -> f64 {
    let mut s = 0.0;
    for sq in scan_forward(b.pieces_mask(PAWN, col)) {
        if is_passed(b, sq, col) {
            s += relative_rank(sq, col) as f64 / 7.0;
        }
    }
    s
}

fn undeveloped(b: &Board, col: usize) -> i32 {
    let minors = b.pieces_mask(KNIGHT, col) | b.pieces_mask(BISHOP, col);
    START_MINORS[col].iter().filter(|&&s| minors & bb(s) != 0).count() as i32
}

fn file_openness(b: &Board, f: u8, col: usize) -> f64 {
    let own = b.pieces_mask(PAWN, col) & file_bb(f);
    let opp = b.pieces_mask(PAWN, 1 - col) & file_bb(f);
    if own != 0 {
        0.0
    } else if opp != 0 {
        0.5
    } else {
        1.0
    }
}

fn rook_files(b: &Board, col: usize) -> f64 {
    let mut s = 0.0;
    for sq in scan_forward(b.pieces_mask(ROOK, col)) {
        s += file_openness(b, sq_file(sq), col);
    }
    s
}

fn centralisation(sq: u8) -> i32 {
    let (f, r) = (sq_file(sq) as i32, sq_rank(sq) as i32);
    -((2 * f - 7).abs().max((2 * r - 7).abs()) / 2)
}

fn king_centre(b: &Board, col: usize) -> f64 {
    b.king(col).map(|k| centralisation(k) as f64).unwrap_or(0.0)
}

fn outpost(b: &Board, sq: u8, col: usize) -> bool {
    let r = relative_rank(sq, col);
    if !(3..=5).contains(&r) {
        return false;
    }
    if b.attackers_mask(col, sq) & b.pieces_mask(PAWN, col) == 0 {
        return false;
    }
    let f = sq_file(sq) as i32;
    for ef in [f - 1, f + 1] {
        if !(0..=7).contains(&ef) {
            continue;
        }
        for esq in scan_forward(b.pieces_mask(PAWN, 1 - col) & file_bb(ef as u8)) {
            if relative_rank(esq, col) > r {
                return false;
            }
        }
    }
    true
}

fn outposts(b: &Board, col: usize) -> i32 {
    let p = b.pieces_mask(KNIGHT, col) | b.pieces_mask(BISHOP, col);
    scan_forward(p).filter(|&s| outpost(b, s, col)).count() as i32
}

fn king_pawn_dist(b: &Board, col: usize) -> f64 {
    let k = match b.king(col) {
        Some(k) => k,
        None => return 0.0,
    };
    let pawns = b.pawns;
    if pawns == 0 {
        return 0.0;
    }
    let total: i32 = scan_forward(pawns).map(|p| square_distance(k, p)).sum();
    total as f64 / pawns.count_ones() as f64 / 7.0
}

fn rook_seventh_active(b: &Board, col: usize) -> i32 {
    let (rank, back) = if col == WHITE { (6u8, 7u8) } else { (1u8, 0u8) };
    let them = 1 - col;
    let pawns = b.pieces_mask(PAWN, them) & rank_bb(rank);
    let king_back = b.king(them).map(|k| sq_rank(k) == back).unwrap_or(false);
    let mut n = 0;
    for r in scan_forward(b.pieces_mask(ROOK, col)) {
        if sq_rank(r) != rank {
            continue;
        }
        if king_back || b.attacks_mask(r) & pawns != 0 {
            n += 1;
        }
    }
    n
}

/// φ̃(t) for the position on `b`, from the perspective of `us` (search_b.phi_tilde).
pub fn phi_tilde(b: &Board, us: usize, root_bal: f64) -> [f64; N_PHI] {
    let them = 1 - us;
    let stm = b.turn;
    let sign = if stm == us { 1.0 } else { -1.0 };
    let mut f = [0.0f64; N_PHI];
    f[0] = (material(b, us, true) - material(b, them, true)) as f64;

    let legal = b.legal_moves();
    let check = b.is_check();
    if check && legal.is_empty() {
        f[1] = sign * -1.0;
    } else if !(legal.is_empty() && !check) {
        let nb = b.push(None);
        let own = legal.len() as f64 / 10.0;
        let opp = nb.legal_moves().len() as f64 / 10.0;
        if stm == us {
            f[3] = own;
            f[4] = opp;
        } else {
            f[3] = opp;
            f[4] = own;
        }
    }
    let mut cc = 0i32;
    for s in CENTER {
        cc += b.attackers_mask(us, s).count_ones() as i32 - b.attackers_mask(them, s).count_ones() as i32;
    }
    f[2] = cc as f64;
    f[5] = (pawn_shield(b, us) - pawn_shield(b, them)) as f64;
    f[6] = attacks_on_zone(b, us, them) as f64;
    let (iu, du) = pawn_structure(b, us);
    let (it, dt) = pawn_structure(b, them);
    f[7] = (iu - it) as f64;
    f[8] = (du - dt) as f64;
    f[9] = passed_score(b, us) - passed_score(b, them);
    f[10] = (undeveloped(b, us) - undeveloped(b, them)) as f64;
    f[11] = rook_files(b, us) - rook_files(b, them);
    let npm = material(b, WHITE, false) + material(b, BLACK, false);
    let kc = king_centre(b, us) - king_centre(b, them);
    if npm <= 13 {
        f[12] = kc;
    } else {
        f[13] = kc;
    }
    f[14] = root_bal * -(npm as f64) / 3.0;
    f[15] = (outposts(b, us) - outposts(b, them)) as f64;
    let bu = b.pieces_mask(BISHOP, us).count_ones();
    let bt = b.pieces_mask(BISHOP, them).count_ones();
    f[16] = ((bu >= 2) as i32 - (bt >= 2) as i32) as f64;
    if npm <= 13 {
        f[17] = king_pawn_dist(b, us) - king_pawn_dist(b, them);
        f[19] = attacks_on_zone(b, them, us) as f64;
    }
    f[18] = (rook_seventh_active(b, us) - rook_seventh_active(b, them)) as f64;
    f
}

fn castle_rights(b: &Board, col: usize) -> i32 {
    (b.castling & if col == WHITE { BB_RANK_1 } else { rank_bb(7) }).count_ones() as i32
}

/// lookahead.move_features (ψ) for a legal move.
pub fn move_features(b: &Board, m: Move, last_capture_sq: Option<u8>) -> [f64; N_PSI] {
    let us = b.turn;
    let piece = b.piece_type_at(m.from);
    let is_cap = b.is_capture(m);
    let castles = b.is_castling(m);
    let to_rank = relative_rank(m.to, us);
    let from_rank = relative_rank(m.from, us);
    let before = castle_rights(b, us);
    let after = b.push(Some(m));
    let lost = before - castle_rights(&after, us);
    let mut f = [0.0f64; N_PSI];
    f[0] = is_cap as i32 as f64;
    f[1] = after.is_check() as i32 as f64;
    f[2] = (is_cap && last_capture_sq == Some(m.to)) as i32 as f64;
    f[3] = (m.promo == QUEEN) as i32 as f64;
    f[4] = (m.promo != 0 && m.promo != QUEEN) as i32 as f64;
    f[5] = castles as i32 as f64;
    f[6] = (lost > 0 && !castles) as i32 as f64;
    f[7] = (piece == QUEEN && b.fullmove <= 10) as i32 as f64;
    f[8] = (piece != PAWN && piece != KING && to_rank < from_rank) as i32 as f64;
    f[9] = if piece != KING { (to_rank - from_rank) as f64 / 7.0 } else { 0.0 };
    f[10] = (piece == PAWN && CENTER.contains(&m.to)) as i32 as f64;
    f[11] = (piece == KNIGHT) as i32 as f64;
    f[12] = (piece == BISHOP) as i32 as f64;
    f[13] = (piece == ROOK) as i32 as f64;
    f[14] = (piece == QUEEN) as i32 as f64;
    f[15] = (piece == KING) as i32 as f64;
    f
}
