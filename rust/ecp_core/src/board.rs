//! A line-by-line port of the parts of python-chess 2.0 (`chess/__init__.py`) that the
//! variant B search uses: bitboards, FEN parsing, `push`, attack masks and, above all, legal
//! move generation *in the same order* as python-chess. The order matters: the search breaks
//! ties by taking the first move generated, so a different order would evaluate a different
//! line. Function names follow python-chess (`_generate_moves` -> `gen_moves`, ...).
//!
//! Standard chess only (no chess960, no variants). Colours: WHITE = 1, BLACK = 0, as in
//! python-chess. Piece types: PAWN = 1 ... KING = 6. Squares: a1 = 0 ... h8 = 63.

use std::sync::OnceLock;

pub type Bb = u64;
pub const WHITE: usize = 1;
pub const BLACK: usize = 0;
pub const PAWN: u8 = 1;
pub const KNIGHT: u8 = 2;
pub const BISHOP: u8 = 3;
pub const ROOK: u8 = 4;
pub const QUEEN: u8 = 5;
pub const KING: u8 = 6;

pub const BB_ALL: Bb = u64::MAX;
pub const BB_FILE_A: Bb = 0x0101_0101_0101_0101;
pub const BB_RANK_1: Bb = 0xff;
pub const BB_LIGHT_SQUARES: Bb = 0x55aa_55aa_55aa_55aa;
pub const BB_DARK_SQUARES: Bb = 0xaa55_aa55_aa55_aa55;

pub const E1: u8 = 4;
pub const E8: u8 = 60;
pub const A1: u8 = 0;
pub const H1: u8 = 7;
pub const A8: u8 = 56;
pub const H8: u8 = 63;
pub const C1: u8 = 2;
pub const G1: u8 = 6;
pub const C8: u8 = 58;
pub const G8: u8 = 62;
pub const D1: u8 = 3;
pub const F1: u8 = 5;
pub const D8: u8 = 59;
pub const F8: u8 = 61;

#[inline]
pub const fn bb(sq: u8) -> Bb {
    1u64 << sq
}
#[inline]
pub const fn file_bb(f: u8) -> Bb {
    BB_FILE_A << f
}
#[inline]
pub const fn rank_bb(r: u8) -> Bb {
    BB_RANK_1 << (8 * r)
}
#[inline]
pub fn sq_file(sq: u8) -> u8 {
    sq & 7
}
#[inline]
pub fn sq_rank(sq: u8) -> u8 {
    sq >> 3
}
#[inline]
pub fn msb(b: Bb) -> u8 {
    63 - b.leading_zeros() as u8
}
#[inline]
pub fn square_distance(a: u8, b: u8) -> i32 {
    let df = (sq_file(a) as i32 - sq_file(b) as i32).abs();
    let dr = (sq_rank(a) as i32 - sq_rank(b) as i32).abs();
    df.max(dr)
}

/// Iterate the squares of a bitboard from the highest to the lowest (python-chess `scan_reversed`).
pub struct ScanReversed(Bb);
impl Iterator for ScanReversed {
    type Item = u8;
    #[inline]
    fn next(&mut self) -> Option<u8> {
        if self.0 == 0 {
            return None;
        }
        let s = msb(self.0);
        self.0 ^= bb(s);
        Some(s)
    }
}
#[inline]
pub fn scan_reversed(b: Bb) -> ScanReversed {
    ScanReversed(b)
}
/// Iterate from the lowest square up (python-chess `scan_forward`, used by `SquareSet` iteration).
pub struct ScanForward(Bb);
impl Iterator for ScanForward {
    type Item = u8;
    #[inline]
    fn next(&mut self) -> Option<u8> {
        if self.0 == 0 {
            return None;
        }
        let s = self.0.trailing_zeros() as u8;
        self.0 &= self.0 - 1;
        Some(s)
    }
}
#[inline]
pub fn scan_forward(b: Bb) -> ScanForward {
    ScanForward(b)
}

// ------------------------------------------------------------------------------------ tables

pub struct Tables {
    pub knight: [Bb; 64],
    pub king: [Bb; 64],
    pub pawn: [[Bb; 64]; 2], // pawn[colour][square]: squares attacked by a pawn of that colour
    ray_dir: [[Bb; 64]; 8],  // empty-board ray from a square in each direction (square excluded)
    pub rays: Vec<Bb>,       // 64 x 64: python-chess BB_RAYS (full line through a and b, or 0)
}

// Directions: N, E, NE, NW (increasing square index), then S, W, SE, SW (decreasing).
const DIRS: [(i32, i32); 8] = [(0, 1), (1, 0), (1, 1), (-1, 1), (0, -1), (-1, 0), (1, -1), (-1, -1)];
const D_N: usize = 0;
const D_E: usize = 1;
const D_NE: usize = 2;
const D_NW: usize = 3;
const D_S: usize = 4;
const D_W: usize = 5;
const D_SE: usize = 6;
const D_SW: usize = 7;

fn step_attacks(sq: u8, deltas: &[(i32, i32)]) -> Bb {
    let (f, r) = (sq_file(sq) as i32, sq_rank(sq) as i32);
    let mut out = 0;
    for &(df, dr) in deltas {
        let (ff, rr) = (f + df, r + dr);
        if (0..8).contains(&ff) && (0..8).contains(&rr) {
            out |= bb((rr * 8 + ff) as u8);
        }
    }
    out
}

pub fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = Tables {
            knight: [0; 64],
            king: [0; 64],
            pawn: [[0; 64]; 2],
            ray_dir: [[0; 64]; 8],
            rays: vec![0; 64 * 64],
        };
        let kn = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)];
        let kg = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];
        for sq in 0..64u8 {
            t.knight[sq as usize] = step_attacks(sq, &kn);
            t.king[sq as usize] = step_attacks(sq, &kg);
            t.pawn[WHITE][sq as usize] = step_attacks(sq, &[(-1, 1), (1, 1)]);
            t.pawn[BLACK][sq as usize] = step_attacks(sq, &[(-1, -1), (1, -1)]);
            for (d, &(df, dr)) in DIRS.iter().enumerate() {
                let (mut f, mut r) = (sq_file(sq) as i32 + df, sq_rank(sq) as i32 + dr);
                let mut ray = 0;
                while (0..8).contains(&f) && (0..8).contains(&r) {
                    ray |= bb((r * 8 + f) as u8);
                    f += df;
                    r += dr;
                }
                t.ray_dir[d][sq as usize] = ray;
            }
        }
        // BB_RAYS, as python-chess `_rays()`: diagonal first, then rank, then file.
        for a in 0..64u8 {
            for b in 0..64u8 {
                let ba = bb(a);
                let bbb = bb(b);
                let da = diag_empty(&t, a);
                let v = if da & bbb != 0 {
                    (da & diag_empty(&t, b)) | ba | bbb
                } else if rank_empty(&t, a) & bbb != 0 {
                    rank_empty(&t, a) | ba
                } else if file_empty(&t, a) & bbb != 0 {
                    file_empty(&t, a) | ba
                } else {
                    0
                };
                t.rays[a as usize * 64 + b as usize] = v;
            }
        }
        t
    })
}

fn diag_empty(t: &Tables, s: u8) -> Bb {
    let s = s as usize;
    t.ray_dir[D_NE][s] | t.ray_dir[D_NW][s] | t.ray_dir[D_SE][s] | t.ray_dir[D_SW][s]
}
fn rank_empty(t: &Tables, s: u8) -> Bb {
    t.ray_dir[D_E][s as usize] | t.ray_dir[D_W][s as usize]
}
fn file_empty(t: &Tables, s: u8) -> Bb {
    t.ray_dir[D_N][s as usize] | t.ray_dir[D_S][s as usize]
}

#[inline]
fn slide(t: &Tables, d: usize, sq: u8, occ: Bb) -> Bb {
    let ray = t.ray_dir[d][sq as usize];
    let blockers = ray & occ;
    if blockers == 0 {
        return ray;
    }
    let first = if d < 4 { blockers.trailing_zeros() as u8 } else { msb(blockers) };
    ray ^ t.ray_dir[d][first as usize]
}

/// python-chess BB_RANK_ATTACKS[sq][BB_RANK_MASKS[sq] & occ]
#[inline]
pub fn rank_attacks(sq: u8, occ: Bb) -> Bb {
    let t = tables();
    slide(t, D_E, sq, occ) | slide(t, D_W, sq, occ)
}
/// python-chess BB_FILE_ATTACKS[sq][BB_FILE_MASKS[sq] & occ]
#[inline]
pub fn file_attacks(sq: u8, occ: Bb) -> Bb {
    let t = tables();
    slide(t, D_N, sq, occ) | slide(t, D_S, sq, occ)
}
/// python-chess BB_DIAG_ATTACKS[sq][BB_DIAG_MASKS[sq] & occ] (both diagonals)
#[inline]
pub fn diag_attacks(sq: u8, occ: Bb) -> Bb {
    let t = tables();
    slide(t, D_NE, sq, occ) | slide(t, D_NW, sq, occ) | slide(t, D_SE, sq, occ) | slide(t, D_SW, sq, occ)
}
#[inline]
pub fn ray(a: u8, b: u8) -> Bb {
    tables().rays[a as usize * 64 + b as usize]
}
/// python-chess `between`: squares strictly between a and b on a line (0 if not aligned).
#[inline]
pub fn between(a: u8, b: u8) -> Bb {
    let x = ray(a, b) & ((BB_ALL << a) ^ (BB_ALL << b));
    x & x.wrapping_sub(1)
}

// ------------------------------------------------------------------------------------ moves

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Move {
    pub from: u8,
    pub to: u8,
    pub promo: u8, // 0 = none, else KNIGHT..QUEEN
}

impl Move {
    #[inline]
    pub fn new(from: u8, to: u8) -> Move {
        Move { from, to, promo: 0 }
    }
    #[inline]
    pub fn promo(from: u8, to: u8, p: u8) -> Move {
        Move { from, to, promo: p }
    }
    pub fn uci(&self) -> String {
        let mut s = String::with_capacity(5);
        for sq in [self.from, self.to] {
            s.push((b'a' + sq_file(sq)) as char);
            s.push((b'1' + sq_rank(sq)) as char);
        }
        if self.promo != 0 {
            s.push(b" pnbrqk"[self.promo as usize] as char);
        }
        s
    }
    pub fn from_uci(u: &str) -> Option<Move> {
        let c = u.as_bytes();
        if c.len() < 4 {
            return None;
        }
        let sq = |f: u8, r: u8| -> Option<u8> {
            if (b'a'..=b'h').contains(&f) && (b'1'..=b'8').contains(&r) {
                Some((r - b'1') * 8 + (f - b'a'))
            } else {
                None
            }
        };
        let from = sq(c[0], c[1])?;
        let to = sq(c[2], c[3])?;
        let promo = if c.len() >= 5 {
            match c[4] {
                b'n' => KNIGHT,
                b'b' => BISHOP,
                b'r' => ROOK,
                b'q' => QUEEN,
                _ => return None,
            }
        } else {
            0
        };
        Some(Move { from, to, promo })
    }
}

// ------------------------------------------------------------------------------------ board

#[derive(Clone, Copy, Debug)]
pub struct Board {
    pub pawns: Bb,
    pub knights: Bb,
    pub bishops: Bb,
    pub rooks: Bb,
    pub queens: Bb,
    pub kings: Bb,
    pub occ_co: [Bb; 2],
    pub occupied: Bb,
    pub turn: usize,
    /// Castling rights, always clean (python-chess `clean_castling_rights()`; see `from_fen`).
    pub castling: Bb,
    pub ep: Option<u8>,
    pub halfmove: u32,
    pub fullmove: u32,
}

impl Board {
    pub fn from_fen(fen: &str) -> Result<Board, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return Err(format!("bad FEN: {fen}"));
        }
        let mut b = Board {
            pawns: 0,
            knights: 0,
            bishops: 0,
            rooks: 0,
            queens: 0,
            kings: 0,
            occ_co: [0; 2],
            occupied: 0,
            turn: WHITE,
            castling: 0,
            ep: None,
            halfmove: 0,
            fullmove: 1,
        };
        let mut rank: i32 = 7;
        let mut file: i32 = 0;
        for c in parts[0].chars() {
            match c {
                '/' => {
                    rank -= 1;
                    file = 0;
                }
                '1'..='8' => file += c as i32 - '0' as i32,
                _ => {
                    let pt = match c.to_ascii_lowercase() {
                        'p' => PAWN,
                        'n' => KNIGHT,
                        'b' => BISHOP,
                        'r' => ROOK,
                        'q' => QUEEN,
                        'k' => KING,
                        _ => return Err(format!("bad piece {c} in {fen}")),
                    };
                    if !(0..8).contains(&rank) || !(0..8).contains(&file) {
                        return Err(format!("bad board in {fen}"));
                    }
                    let col = if c.is_ascii_uppercase() { WHITE } else { BLACK };
                    b.set_piece_at((rank * 8 + file) as u8, pt, col);
                    file += 1;
                }
            }
        }
        b.turn = match parts[1] {
            "w" => WHITE,
            "b" => BLACK,
            _ => return Err(format!("bad turn in {fen}")),
        };
        // Standard castling flags, then python-chess `clean_castling_rights()` (non-chess960):
        // rooks on a1/h1/a8/h8 and a unique king on e1/e8.
        let mut raw = 0;
        for c in parts[2].chars() {
            raw |= match c {
                'K' => bb(H1),
                'Q' => bb(A1),
                'k' => bb(H8),
                'q' => bb(A8),
                _ => 0,
            };
        }
        let castling = raw & b.rooks;
        let mut w = castling & BB_RANK_1 & b.occ_co[WHITE] & (bb(A1) | bb(H1));
        let mut k = castling & rank_bb(7) & b.occ_co[BLACK] & (bb(A8) | bb(H8));
        if b.king(WHITE) != Some(E1) {
            w = 0;
        }
        if b.king(BLACK) != Some(E8) {
            k = 0;
        }
        b.castling = w | k;
        b.ep = if parts[3] == "-" {
            None
        } else {
            let c = parts[3].as_bytes();
            Some((c[1] - b'1') * 8 + (c[0] - b'a'))
        };
        if parts.len() >= 6 {
            b.halfmove = parts[4].parse().unwrap_or(0);
            b.fullmove = parts[5].parse().unwrap_or(1);
        }
        Ok(b)
    }

    #[inline]
    pub fn piece_type_at(&self, sq: u8) -> u8 {
        let m = bb(sq);
        if self.occupied & m == 0 {
            0
        } else if self.pawns & m != 0 {
            PAWN
        } else if self.knights & m != 0 {
            KNIGHT
        } else if self.bishops & m != 0 {
            BISHOP
        } else if self.rooks & m != 0 {
            ROOK
        } else if self.queens & m != 0 {
            QUEEN
        } else {
            KING
        }
    }
    #[inline]
    pub fn pieces_mask(&self, pt: u8, col: usize) -> Bb {
        let m = match pt {
            PAWN => self.pawns,
            KNIGHT => self.knights,
            BISHOP => self.bishops,
            ROOK => self.rooks,
            QUEEN => self.queens,
            _ => self.kings,
        };
        m & self.occ_co[col]
    }
    #[inline]
    pub fn king(&self, col: usize) -> Option<u8> {
        let m = self.kings & self.occ_co[col];
        if m == 0 {
            None
        } else {
            Some(msb(m))
        }
    }
    #[inline]
    pub fn color_at(&self, sq: u8) -> Option<usize> {
        if self.occ_co[WHITE] & bb(sq) != 0 {
            Some(WHITE)
        } else if self.occ_co[BLACK] & bb(sq) != 0 {
            Some(BLACK)
        } else {
            None
        }
    }

    fn remove_piece_at(&mut self, sq: u8) -> u8 {
        let pt = self.piece_type_at(sq);
        let m = !bb(sq);
        match pt {
            0 => return 0,
            PAWN => self.pawns &= m,
            KNIGHT => self.knights &= m,
            BISHOP => self.bishops &= m,
            ROOK => self.rooks &= m,
            QUEEN => self.queens &= m,
            _ => self.kings &= m,
        }
        self.occupied &= m;
        self.occ_co[WHITE] &= m;
        self.occ_co[BLACK] &= m;
        pt
    }
    fn set_piece_at(&mut self, sq: u8, pt: u8, col: usize) {
        self.remove_piece_at(sq);
        let m = bb(sq);
        match pt {
            PAWN => self.pawns |= m,
            KNIGHT => self.knights |= m,
            BISHOP => self.bishops |= m,
            ROOK => self.rooks |= m,
            QUEEN => self.queens |= m,
            _ => self.kings |= m,
        }
        self.occupied |= m;
        self.occ_co[col] |= m;
    }

    // -------------------------------------------------------------------------------- attacks

    pub fn attacks_mask(&self, sq: u8) -> Bb {
        let m = bb(sq);
        let t = tables();
        if m & self.pawns != 0 {
            let col = if m & self.occ_co[WHITE] != 0 { WHITE } else { BLACK };
            t.pawn[col][sq as usize]
        } else if m & self.knights != 0 {
            t.knight[sq as usize]
        } else if m & self.kings != 0 {
            t.king[sq as usize]
        } else {
            let mut a = 0;
            if m & self.bishops != 0 || m & self.queens != 0 {
                a = diag_attacks(sq, self.occupied);
            }
            if m & self.rooks != 0 || m & self.queens != 0 {
                a |= rank_attacks(sq, self.occupied) | file_attacks(sq, self.occupied);
            }
            a
        }
    }

    pub fn attackers_mask_occ(&self, col: usize, sq: u8, occ: Bb) -> Bb {
        let t = tables();
        let qr = self.queens | self.rooks;
        let qb = self.queens | self.bishops;
        let a = (t.king[sq as usize] & self.kings)
            | (t.knight[sq as usize] & self.knights)
            | (rank_attacks(sq, occ) & qr)
            | (file_attacks(sq, occ) & qr)
            | (diag_attacks(sq, occ) & qb)
            | (t.pawn[1 - col][sq as usize] & self.pawns);
        a & self.occ_co[col]
    }
    #[inline]
    pub fn attackers_mask(&self, col: usize, sq: u8) -> Bb {
        self.attackers_mask_occ(col, sq, self.occupied)
    }
    #[inline]
    pub fn is_attacked_by(&self, col: usize, sq: u8) -> bool {
        self.attackers_mask(col, sq) != 0
    }
    pub fn checkers_mask(&self) -> Bb {
        let mut c = 0;
        for k in scan_reversed(self.kings & self.occ_co[self.turn]) {
            c |= self.attackers_mask(1 - self.turn, k);
        }
        c
    }
    #[inline]
    pub fn is_check(&self) -> bool {
        self.checkers_mask() != 0
    }

    fn pin_mask_one(&self, col: usize, sq: u8, king: u8) -> Bb {
        let sq_mask = bb(sq);
        let rq = self.rooks | self.queens;
        let bq = self.bishops | self.queens;
        let fams: [(Bb, Bb); 3] = [(file_attacks(king, 0), rq), (rank_attacks(king, 0), rq), (diag_attacks(king, 0), bq)];
        for (rays, sliders) in fams {
            if rays & sq_mask != 0 {
                let snipers = rays & sliders & self.occ_co[1 - col];
                for sniper in scan_reversed(snipers) {
                    if between(sniper, king) & (self.occupied | sq_mask) == sq_mask {
                        return ray(king, sniper);
                    }
                }
                break;
            }
        }
        BB_ALL
    }
    pub fn pin_mask(&self, col: usize, sq: u8) -> Bb {
        let mut mask = BB_ALL;
        for k in scan_reversed(self.occ_co[col] & self.kings) {
            mask &= self.pin_mask_one(col, sq, k);
        }
        mask
    }
    pub fn is_pinned(&self, col: usize, sq: u8) -> bool {
        self.pin_mask(col, sq) != BB_ALL
    }

    // -------------------------------------------------------------------------------- move tests

    #[inline]
    pub fn is_en_passant(&self, m: Move) -> bool {
        let d = (m.to as i32 - m.from as i32).abs();
        self.ep == Some(m.to) && self.pawns & bb(m.from) != 0 && (d == 7 || d == 9) && self.occupied & bb(m.to) == 0
    }
    #[inline]
    pub fn is_capture(&self, m: Move) -> bool {
        let touched = bb(m.from) ^ bb(m.to);
        touched & self.occ_co[1 - self.turn] != 0 || self.is_en_passant(m)
    }
    #[inline]
    pub fn is_zeroing(&self, m: Move) -> bool {
        let touched = bb(m.from) ^ bb(m.to);
        touched & self.pawns != 0 || touched & self.occ_co[1 - self.turn] != 0
    }
    #[inline]
    pub fn is_castling(&self, m: Move) -> bool {
        if self.kings & bb(m.from) != 0 {
            let diff = sq_file(m.from) as i32 - sq_file(m.to) as i32;
            return diff.abs() > 1 || self.rooks & self.occ_co[self.turn] & bb(m.to) != 0;
        }
        false
    }

    fn to_chess960(&self, m: Move) -> Move {
        if m.from == E1 && self.kings & bb(E1) != 0 {
            if m.to == G1 && self.rooks & bb(G1) == 0 {
                return Move::new(E1, H1);
            } else if m.to == C1 && self.rooks & bb(C1) == 0 {
                return Move::new(E1, A1);
            }
        } else if m.from == E8 && self.kings & bb(E8) != 0 {
            if m.to == G8 && self.rooks & bb(G8) == 0 {
                return Move::new(E8, H8);
            } else if m.to == C8 && self.rooks & bb(C8) == 0 {
                return Move::new(E8, A8);
            }
        }
        m
    }
    fn from_chess960(&self, from: u8, to: u8) -> Move {
        if from == E1 && self.kings & bb(E1) != 0 {
            if to == H1 {
                return Move::new(E1, G1);
            } else if to == A1 {
                return Move::new(E1, C1);
            }
        } else if from == E8 && self.kings & bb(E8) != 0 {
            if to == H8 {
                return Move::new(E8, G8);
            } else if to == A8 {
                return Move::new(E8, C8);
            }
        }
        Move::new(from, to)
    }

    // -------------------------------------------------------------------------------- push

    /// python-chess `push` (copy-make). `None` is the null move.
    pub fn push(&self, mv: Option<Move>) -> Board {
        let mut b = *self;
        let ep_old = b.ep;
        b.ep = None;
        b.halfmove += 1;
        if b.turn == BLACK {
            b.fullmove += 1;
        }
        let m = match mv {
            None => {
                b.turn = 1 - b.turn;
                return b;
            }
            Some(m) => self.to_chess960(m),
        };
        if self.is_zeroing(m) {
            b.halfmove = 0;
        }
        let from_bb = bb(m.from);
        let to_bb = bb(m.to);
        let mut pt = b.remove_piece_at(m.from);
        let mut capture_sq = m.to;
        let mut captured = b.piece_type_at(capture_sq);
        b.castling &= !to_bb & !from_bb;
        if pt == KING {
            b.castling &= if b.turn == WHITE { !BB_RANK_1 } else { !rank_bb(7) };
        } else if captured == KING {
            if b.turn == WHITE && sq_rank(m.to) == 7 {
                b.castling &= !rank_bb(7);
            } else if b.turn == BLACK && sq_rank(m.to) == 0 {
                b.castling &= !BB_RANK_1;
            }
        }
        if pt == PAWN {
            let diff = m.to as i32 - m.from as i32;
            if diff == 16 && sq_rank(m.from) == 1 {
                b.ep = Some(m.from + 8);
            } else if diff == -16 && sq_rank(m.from) == 6 {
                b.ep = Some(m.from - 8);
            } else if Some(m.to) == ep_old && (diff.abs() == 7 || diff.abs() == 9) && captured == 0 {
                capture_sq = if b.turn == WHITE { m.to - 8 } else { m.to + 8 };
                captured = b.remove_piece_at(capture_sq);
            }
        }
        let _ = captured;
        if m.promo != 0 {
            pt = m.promo;
        }
        let castling = pt == KING && b.occ_co[b.turn] & to_bb != 0;
        if castling {
            let a_side = sq_file(m.to) < sq_file(m.from);
            b.remove_piece_at(m.from);
            b.remove_piece_at(m.to);
            let white = b.turn == WHITE;
            if a_side {
                b.set_piece_at(if white { C1 } else { C8 }, KING, b.turn);
                b.set_piece_at(if white { D1 } else { D8 }, ROOK, b.turn);
            } else {
                b.set_piece_at(if white { G1 } else { G8 }, KING, b.turn);
                b.set_piece_at(if white { F1 } else { F8 }, ROOK, b.turn);
            }
        } else {
            b.set_piece_at(m.to, pt, b.turn);
        }
        b.turn = 1 - b.turn;
        b
    }

    // -------------------------------------------------------------------------------- generation

    /// python-chess `_generate_moves` (pseudo-legal, or legal when a king not in check and its
    /// slider blockers are given).
    pub fn gen_moves(&self, from_mask: Bb, to_mask: Bb, king: Option<u8>, blockers: Bb, out: &mut Vec<Move>) {
        let t = tables();
        let us = self.turn;
        let our = self.occ_co[us];
        let non_pawns = our & !self.pawns & from_mask;
        for from in scan_reversed(non_pawns) {
            let mut moves = self.attacks_mask(from) & !our & to_mask;
            if Some(from) == king {
                for to in scan_reversed(moves) {
                    if self.attackers_mask(1 - us, to) == 0 {
                        out.push(Move::new(from, to));
                    }
                }
            } else {
                if let Some(k) = king {
                    if blockers & bb(from) != 0 {
                        moves &= ray(k, from);
                    }
                }
                for to in scan_reversed(moves) {
                    out.push(Move::new(from, to));
                }
            }
        }
        if from_mask & self.kings != 0 {
            self.gen_castling(from_mask, to_mask, out);
        }
        let mut pawns = self.pawns & our & from_mask;
        if pawns == 0 {
            return;
        }
        let backranks = BB_RANK_1 | rank_bb(7);
        let targets = self.occ_co[1 - us] & to_mask;
        // python-chess finds capturers with shifted targets; this is the same set.
        let mut capturers = 0;
        for s in scan_forward(pawns) {
            if t.pawn[us][s as usize] & targets != 0 {
                capturers |= bb(s);
            }
        }
        for from in scan_reversed(capturers) {
            let mut moves = t.pawn[us][from as usize] & targets;
            if let Some(k) = king {
                if blockers & bb(from) != 0 {
                    moves &= ray(k, from);
                }
            }
            for to in scan_reversed(moves) {
                if bb(to) & backranks != 0 {
                    for p in [QUEEN, ROOK, BISHOP, KNIGHT] {
                        out.push(Move::promo(from, to, p));
                    }
                } else {
                    out.push(Move::new(from, to));
                }
            }
        }
        if let Some(k) = king {
            pawns &= !blockers | file_bb(sq_file(k));
        }
        let (mut single, mut double);
        if us == WHITE {
            single = (pawns << 8) & !self.occupied;
            double = (single << 8) & !self.occupied & (rank_bb(2) | rank_bb(3));
        } else {
            single = (pawns >> 8) & !self.occupied;
            double = (single >> 8) & !self.occupied & (rank_bb(5) | rank_bb(4));
        }
        single &= to_mask;
        double &= to_mask;
        for to in scan_reversed(single) {
            let from = if us == BLACK { to + 8 } else { to - 8 };
            if bb(to) & backranks != 0 {
                for p in [QUEEN, ROOK, BISHOP, KNIGHT] {
                    out.push(Move::promo(from, to, p));
                }
            } else {
                out.push(Move::new(from, to));
            }
        }
        for to in scan_reversed(double) {
            let from = if us == BLACK { to + 16 } else { to - 16 };
            out.push(Move::new(from, to));
        }
        if self.ep.is_some() && self.ep != Some(0) {
            let mut eps = Vec::new();
            self.gen_pseudo_ep(from_mask, to_mask, &mut eps);
            for m in eps {
                if king.is_none() || self.is_safe(king.unwrap(), blockers, m) {
                    out.push(m);
                }
            }
        }
    }

    pub fn gen_pseudo_ep(&self, from_mask: Bb, to_mask: Bb, out: &mut Vec<Move>) {
        let ep = match self.ep {
            Some(e) if e != 0 => e,
            _ => return,
        };
        if bb(ep) & to_mask == 0 || bb(ep) & self.occupied != 0 {
            return;
        }
        let t = tables();
        let rank = if self.turn == WHITE { rank_bb(4) } else { rank_bb(3) };
        let capturers = self.pawns & self.occ_co[self.turn] & from_mask & t.pawn[1 - self.turn][ep as usize] & rank;
        for c in scan_reversed(capturers) {
            out.push(Move::new(c, ep));
        }
    }

    fn attacked_for_king(&self, path: Bb, occ: Bb) -> bool {
        scan_reversed(path).any(|sq| self.attackers_mask_occ(1 - self.turn, sq, occ) != 0)
    }

    pub fn gen_castling(&self, from_mask: Bb, to_mask: Bb, out: &mut Vec<Move>) {
        let backrank = if self.turn == WHITE { BB_RANK_1 } else { rank_bb(7) };
        let candidates = self.castling & backrank & to_mask;
        if candidates == 0 {
            return;
        }
        let mut king = self.occ_co[self.turn] & self.kings & backrank & from_mask;
        king &= king.wrapping_neg();
        if king == 0 {
            return;
        }
        let ksq = msb(king);
        for cand in scan_reversed(candidates) {
            let rook = bb(cand);
            let a_side = rook < king;
            let king_to = backrank & if a_side { file_bb(2) } else { file_bb(6) };
            let rook_to = backrank & if a_side { file_bb(3) } else { file_bb(5) };
            let king_path = between(ksq, msb(king_to));
            let rook_path = between(cand, msb(rook_to));
            let blocked = (self.occupied ^ king ^ rook) & (king_path | rook_path | king_to | rook_to) != 0;
            if !(blocked
                || self.attacked_for_king(king_path | king, self.occupied ^ king)
                || self.attacked_for_king(king_to, self.occupied ^ king ^ rook ^ rook_to))
            {
                out.push(self.from_chess960(ksq, cand));
            }
        }
    }

    fn ep_skewered(&self, king: u8, capturer: u8) -> bool {
        let ep = self.ep.unwrap();
        let last_double = if self.turn == WHITE { ep - 8 } else { ep + 8 };
        let occ = (self.occupied & !bb(last_double) & !bb(capturer)) | bb(ep);
        let horiz = self.occ_co[1 - self.turn] & (self.rooks | self.queens);
        if rank_attacks(king, occ) & horiz != 0 {
            return true;
        }
        let diag = self.occ_co[1 - self.turn] & (self.bishops | self.queens);
        diag_attacks(king, occ) & diag != 0
    }

    pub fn slider_blockers(&self, king: u8) -> Bb {
        let rq = self.rooks | self.queens;
        let bq = self.bishops | self.queens;
        let snipers = (rank_attacks(king, 0) & rq) | (file_attacks(king, 0) & rq) | (diag_attacks(king, 0) & bq);
        let mut blockers = 0;
        for sniper in scan_reversed(snipers & self.occ_co[1 - self.turn]) {
            let b = between(king, sniper) & self.occupied;
            if b != 0 && bb(msb(b)) == b {
                blockers |= b;
            }
        }
        blockers & self.occ_co[self.turn]
    }

    fn is_safe(&self, king: u8, blockers: Bb, m: Move) -> bool {
        if m.from == king {
            if self.is_castling(m) {
                true
            } else {
                !self.is_attacked_by(1 - self.turn, m.to)
            }
        } else if self.is_en_passant(m) {
            self.pin_mask(self.turn, m.from) & bb(m.to) != 0 && !self.ep_skewered(king, m.from)
        } else {
            blockers & bb(m.from) == 0 || ray(m.from, m.to) & bb(king) != 0
        }
    }

    fn gen_evasions(&self, king: u8, checkers: Bb, from_mask: Bb, to_mask: Bb, out: &mut Vec<Move>) {
        let t = tables();
        let sliders = checkers & (self.bishops | self.rooks | self.queens);
        let mut attacked = 0;
        for c in scan_reversed(sliders) {
            attacked |= ray(king, c) & !bb(c);
        }
        if bb(king) & from_mask != 0 {
            for to in scan_reversed(t.king[king as usize] & !self.occ_co[self.turn] & !attacked & to_mask) {
                out.push(Move::new(king, to));
            }
        }
        let checker = msb(checkers);
        if bb(checker) == checkers {
            let target = between(king, checker) | checkers;
            self.gen_moves(!self.kings & from_mask, target & to_mask, None, 0, out);
            if let Some(ep) = self.ep {
                if ep != 0 && bb(ep) & target == 0 {
                    let last_double = if self.turn == WHITE { ep - 8 } else { ep + 8 };
                    if last_double == checker {
                        self.gen_pseudo_ep(from_mask, to_mask, out);
                    }
                }
            }
        }
    }

    /// python-chess `generate_legal_moves(from_mask, to_mask)`, same order.
    pub fn legal_moves_masked(&self, from_mask: Bb, to_mask: Bb, out: &mut Vec<Move>) {
        let kings = self.kings & self.occ_co[self.turn];
        if kings == 0 {
            self.gen_moves(from_mask, to_mask, None, 0, out);
            return;
        }
        let king = msb(kings);
        let blockers = self.slider_blockers(king);
        let checkers = self.attackers_mask(1 - self.turn, king);
        if checkers != 0 {
            let mut delicate = kings | blockers;
            if let Some(ep) = self.ep {
                if ep != 0 {
                    delicate |= tables().pawn[1 - self.turn][ep as usize] & self.pawns;
                }
            }
            let mut ev = Vec::with_capacity(16);
            self.gen_evasions(king, checkers, from_mask, to_mask, &mut ev);
            for m in ev {
                if delicate & bb(m.from) == 0 || self.is_safe(king, blockers, m) {
                    out.push(m);
                }
            }
        } else {
            self.gen_moves(from_mask, to_mask, Some(king), blockers, out);
        }
    }

    pub fn legal_moves(&self) -> Vec<Move> {
        let mut v = Vec::with_capacity(48);
        self.legal_moves_masked(BB_ALL, BB_ALL, &mut v);
        v
    }

    fn is_into_check(&self, m: Move) -> bool {
        let kings = self.kings & self.occ_co[self.turn];
        if kings == 0 {
            return false;
        }
        let king = msb(kings);
        let checkers = self.attackers_mask(1 - self.turn, king);
        if checkers != 0 {
            let mut ev = Vec::new();
            self.gen_evasions(king, checkers, bb(m.from), bb(m.to), &mut ev);
            if !ev.contains(&m) {
                return true;
            }
        }
        !self.is_safe(king, self.slider_blockers(king), m)
    }

    pub fn legal_ep(&self, from_mask: Bb, to_mask: Bb, out: &mut Vec<Move>) {
        let mut eps = Vec::new();
        self.gen_pseudo_ep(from_mask, to_mask, &mut eps);
        for m in eps {
            if !self.is_into_check(m) {
                out.push(m);
            }
        }
    }

    /// python-chess `generate_legal_captures()`.
    pub fn legal_captures(&self) -> Vec<Move> {
        let mut v = Vec::with_capacity(16);
        self.legal_moves_masked(BB_ALL, self.occ_co[1 - self.turn], &mut v);
        self.legal_ep(BB_ALL, BB_ALL, &mut v);
        v
    }

    pub fn gives_check(&self, m: Move) -> bool {
        self.push(Some(m)).is_check()
    }

    // -------------------------------------------------------------------------------- game end

    fn has_insufficient_material(&self, col: usize) -> bool {
        let ours = self.occ_co[col];
        if ours & (self.pawns | self.rooks | self.queens) != 0 {
            return false;
        }
        if ours & self.knights != 0 {
            return ours.count_ones() <= 2 && self.occ_co[1 - col] & !self.kings & !self.queens == 0;
        }
        if ours & self.bishops != 0 {
            let same_color = self.bishops & BB_DARK_SQUARES == 0 || self.bishops & BB_LIGHT_SQUARES == 0;
            return same_color && self.pawns == 0 && self.knights == 0;
        }
        true
    }
    pub fn is_insufficient_material(&self) -> bool {
        self.has_insufficient_material(WHITE) && self.has_insufficient_material(BLACK)
    }
    /// python-chess `is_game_over()` (claim_draw=False) for a board searched from a FEN: checkmate,
    /// insufficient material, stalemate or the 75-move rule (fivefold repetition cannot occur
    /// within the few plies we search, since the FEN carries no history).
    pub fn is_game_over_with(&self, n_legal: usize) -> bool {
        n_legal == 0 || self.is_insufficient_material() || self.halfmove >= 150
    }
}
