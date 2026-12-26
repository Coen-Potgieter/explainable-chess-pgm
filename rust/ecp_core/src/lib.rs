//! ecp_core: the variant B search in Rust (docs/design.md §3.8), with Python bindings.
//!
//! The Python reference is src/ecp/search.py + search_b.py; this crate reproduces it move for
//! move (same move generation order, same tie-breaks), and tests/test_search_rs.py checks it.

pub mod board;
pub mod features;
pub mod search;

use board::{Board, Move};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use search::{Evaluator, Sel};

/// `.par_iter()` with the parallel feature, `.iter()` without (same order either way).
macro_rules! maybe_par {
    ($e:expr) => {{
        #[cfg(feature = "parallel")]
        let it = $e.par_iter();
        #[cfg(not(feature = "parallel"))]
        let it = $e.iter();
        it
    }};
}

/// Flattened output of `b_values` over many positions.
#[derive(Default)]
pub struct Batch {
    pub n_moves: Vec<u32>, // per position
    pub moves: Vec<String>,
    pub v0: Vec<f32>,
    pub n: Vec<u32>, // leaves per root move
    pub vals: Vec<f32>,
}

pub fn run_batch(fens: &[String], ev_idx: &[usize], evs: &[Evaluator], depth: u32, k: Option<usize>) -> Result<Batch, String> {
    run_batch_with(fens, ev_idx, evs, |b, ev| search::b_values(b, ev, depth, k))
}

pub fn run_batch_sel(fens: &[String], ev_idx: &[usize], evs: &[Evaluator], depth: u32, reply: Sel, follow: Sel) -> Result<Batch, String> {
    run_batch_with(fens, ev_idx, evs, |b, ev| search::b_values_sel(b, ev, depth, &reply, &follow))
}

pub fn run_batch_ab(fens: &[String], ev_idx: &[usize], evs: &[Evaluator], depth: u32, order_min_d: u32) -> Result<Batch, String> {
    run_batch_with(fens, ev_idx, evs, |b, ev| search::b_values_ab(b, ev, depth, order_min_d))
}

fn run_batch_with<F>(fens: &[String], ev_idx: &[usize], evs: &[Evaluator], f: F) -> Result<Batch, String>
where
    F: Fn(&Board, &Evaluator) -> (Vec<Move>, Vec<f64>, Vec<Vec<f64>>) + Sync,
{
    let per: Vec<Result<(Vec<Move>, Vec<f64>, Vec<Vec<f64>>), String>> = maybe_par!(fens)
        .zip(maybe_par!(ev_idx))
        .map(|(fen, &e)| {
            let b = Board::from_fen(fen)?;
            Ok(f(&b, &evs[e]))
        })
        .collect();
    let mut out = Batch::default();
    for r in per {
        let (ms, v0, leaves) = r?;
        out.n_moves.push(ms.len() as u32);
        for ((m, v), lv) in ms.iter().zip(v0).zip(leaves) {
            out.moves.push(m.uci());
            out.v0.push(v as f32);
            out.n.push(lv.len() as u32);
            out.vals.extend(lv.iter().map(|&x| x as f32));
        }
    }
    Ok(out)
}

/// Flattened output of `b_leaf_phi` over many positions: leaf φ̃ as rows of N_PHI.
#[derive(Default)]
pub struct LeafBatch {
    pub n_moves: Vec<u32>,
    pub moves: Vec<String>,
    pub n: Vec<u32>,
    pub phi: Vec<f32>,
}

pub fn run_leaf_batch(fens: &[String], ev_idx: &[usize], evs: &[Evaluator], depth: u32, k: Option<usize>) -> Result<LeafBatch, String> {
    let per: Vec<Result<(Vec<Move>, Vec<Vec<[f64; features::N_PHI]>>), String>> = maybe_par!(fens)
        .zip(maybe_par!(ev_idx))
        .map(|(fen, &e)| {
            let b = Board::from_fen(fen)?;
            Ok(search::b_leaf_phi(&b, &evs[e], depth, k))
        })
        .collect();
    let mut out = LeafBatch::default();
    for r in per {
        let (ms, leaves) = r?;
        out.n_moves.push(ms.len() as u32);
        for (m, lv) in ms.iter().zip(leaves) {
            out.moves.push(m.uci());
            out.n.push(lv.len() as u32);
            for f in lv {
                out.phi.extend(f.iter().map(|&x| x as f32));
            }
        }
    }
    Ok(out)
}

#[cfg(feature = "python")]
mod py {
    use super::*;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::PyBytes;

    fn board(fen: &str) -> PyResult<Board> {
        Board::from_fen(fen).map_err(PyValueError::new_err)
    }
    fn mv(b: &Board, uci: &str) -> PyResult<Move> {
        let m = Move::from_uci(uci).ok_or_else(|| PyValueError::new_err(format!("bad move {uci}")))?;
        if !b.legal_moves().contains(&m) {
            return Err(PyValueError::new_err(format!("illegal move {uci}")));
        }
        Ok(m)
    }
    fn evaluator(e: (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)) -> PyResult<Evaluator> {
        let (pm, ps, qm, qs) = e;
        let a20 = |v: Vec<f64>| -> PyResult<[f64; features::N_PHI]> {
            v.try_into().map_err(|_| PyValueError::new_err("phi arrays must have length 20"))
        };
        let a16 = |v: Vec<f64>| -> PyResult<[f64; features::N_PSI]> {
            v.try_into().map_err(|_| PyValueError::new_err("psi arrays must have length 16"))
        };
        Ok(Evaluator { phi_mean: a20(pm)?, phi_scale: a20(ps)?, psi_mean: a16(qm)?, psi_scale: a16(qs)? })
    }

    /// Legal moves in python-chess order (UCI).
    #[pyfunction]
    fn legal_moves(fen: &str) -> PyResult<Vec<String>> {
        Ok(board(fen)?.legal_moves().iter().map(|m| m.uci()).collect())
    }
    /// generate_legal_captures() in python-chess order.
    #[pyfunction]
    fn legal_captures(fen: &str) -> PyResult<Vec<String>> {
        Ok(board(fen)?.legal_captures().iter().map(|m| m.uci()).collect())
    }
    /// The FEN-relevant state after pushing a UCI move: legal moves of the new position.
    #[pyfunction]
    fn legal_after(fen: &str, uci: &str) -> PyResult<Vec<String>> {
        let b = board(fen)?;
        let m = mv(&b, uci)?;
        Ok(b.push(Some(m)).legal_moves().iter().map(|m| m.uci()).collect())
    }
    /// Legal moves after a null move (as features.null_pushed).
    #[pyfunction]
    fn legal_after_null(fen: &str) -> PyResult<Vec<String>> {
        Ok(board(fen)?.push(None).legal_moves().iter().map(|m| m.uci()).collect())
    }
    /// (is_check, is_game_over, is_insufficient_material)
    #[pyfunction]
    fn status(fen: &str) -> PyResult<(bool, bool, bool)> {
        let b = board(fen)?;
        let n = b.legal_moves().len();
        Ok((b.is_check(), b.is_game_over_with(n), b.is_insufficient_material()))
    }
    /// φ̃ in `PHI` order, from the perspective of `us` (true = white).
    #[pyfunction]
    fn phi(fen: &str, us_white: bool, root_bal: f64) -> PyResult<Vec<f64>> {
        let b = board(fen)?;
        Ok(features::phi_tilde(&b, us_white as usize, root_bal).to_vec())
    }
    #[pyfunction]
    fn root_balance(fen: &str) -> PyResult<f64> {
        Ok(features::root_balance(&board(fen)?))
    }
    /// ψ (MOVE_FEATURES) of a legal move.
    #[pyfunction]
    #[pyo3(signature = (fen, uci, last_capture_sq=None))]
    fn move_features(fen: &str, uci: &str, last_capture_sq: Option<u8>) -> PyResult<Vec<f64>> {
        let b = board(fen)?;
        let m = mv(&b, uci)?;
        Ok(features::move_features(&b, m, last_capture_sq).to_vec())
    }
    /// search.resolve_pv from the position: (value, line as UCI).
    #[pyfunction]
    fn resolve_pv(fen: &str) -> PyResult<(f64, Vec<String>)> {
        let (v, line) = search::resolve_pv(&board(fen)?, -search::INF, search::INF, 0, 6, 2);
        Ok((v, line.iter().map(|m| m.uci()).collect()))
    }
    /// search_b.searched_moves (UCI, in returned order).
    #[pyfunction]
    #[pyo3(signature = (fen, ev, k, last_capture_sq=None))]
    fn searched_moves(fen: &str, ev: (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), k: Option<usize>,
                      last_capture_sq: Option<u8>) -> PyResult<Vec<String>> {
        let b = board(fen)?;
        let ev = evaluator(ev)?;
        let legal = b.legal_moves();
        Ok(search::searched_moves(&b, &legal, &ev, k, last_capture_sq).iter().map(|m| m.uci()).collect())
    }
    /// numpy-compatible argsort (exposed for testing).
    #[pyfunction]
    fn np_argsort(v: Vec<f64>) -> Vec<usize> {
        search::np_argsort(&v)
    }
    /// search_b.b_values for one position: (moves, v0, leaves).
    #[pyfunction]
    #[pyo3(signature = (fen, ev, depth, k))]
    fn b_values(fen: &str, ev: (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), depth: u32, k: Option<usize>)
                -> PyResult<(Vec<String>, Vec<f64>, Vec<Vec<f64>>)> {
        let b = board(fen)?;
        let ev = evaluator(ev)?;
        let (ms, v0, lv) = search::b_values(&b, &ev, depth, k);
        Ok((ms.iter().map(|m| m.uci()).collect(), v0, lv))
    }
    /// Many positions in parallel (rayon). Returns (n_moves, moves, v0 bytes, n bytes, vals bytes);
    /// the byte strings are little-endian u32/f32 arrays for np.frombuffer.
    #[pyfunction]
    #[pyo3(signature = (fens, ev_idx, evs, depth, k, threads=0))]
    fn b_values_batch<'py>(py: Python<'py>, fens: Vec<String>, ev_idx: Vec<usize>,
                           evs: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)>, depth: u32, k: Option<usize>,
                           threads: usize) -> PyResult<(Vec<u32>, Vec<String>, Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        if fens.len() != ev_idx.len() {
            return Err(PyValueError::new_err("fens and ev_idx differ in length"));
        }
        let evs: Vec<Evaluator> = evs.into_iter().map(evaluator).collect::<PyResult<_>>()?;
        if ev_idx.iter().any(|&i| i >= evs.len()) {
            return Err(PyValueError::new_err("ev_idx out of range"));
        }
        let res = py.allow_threads(|| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| e.to_string())?;
            pool.install(|| run_batch(&fens, &ev_idx, &evs, depth, k))
        }).map_err(PyValueError::new_err)?;
        let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let u32b = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        Ok((res.n_moves, res.moves, PyBytes::new_bound(py, &f32b(&res.v0)), PyBytes::new_bound(py, &u32b(&res.n)),
            PyBytes::new_bound(py, &f32b(&res.vals))))
    }

    /// sel = (k, rank, reduce, calibrate), rank one of "habit", "policy", "value", "danger".
    fn sel(s: (Option<usize>, String, bool, bool)) -> PyResult<Sel> {
        let rank = match s.1.as_str() {
            "habit" => search::Rank::Habit,
            "policy" => search::Rank::Policy,
            "value" => search::Rank::Value,
            "danger" => search::Rank::Danger,
            r => return Err(PyValueError::new_err(format!("unknown rank {r}"))),
        };
        Ok(Sel { k: s.0, rank, reduce: s.2, calibrate: s.3 })
    }
    /// search_b.select_moves: (searched, rest) as UCI. root = (root mover is white, root balance),
    /// used by the danger ranking.
    #[pyfunction]
    #[pyo3(signature = (fen, ev, sel_, last_capture_sq=None, root=None))]
    fn select_moves(fen: &str, ev: (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), sel_: (Option<usize>, String, bool, bool),
                    last_capture_sq: Option<u8>, root: Option<(bool, f64)>) -> PyResult<(Vec<String>, Vec<String>)> {
        let b = board(fen)?;
        let ev = evaluator(ev)?;
        let legal = b.legal_moves();
        let root = root.map(|(w, rb)| (w as usize, rb)).unwrap_or((1 - b.turn, 0.0));
        let (s, r) = search::select_moves(&b, &legal, &ev, &sel(sel_)?, last_capture_sq, root);
        Ok((s.iter().map(|m| m.uci()).collect(), r.iter().map(|m| m.uci()).collect()))
    }
    /// search_b.b_values_sel for one position.
    #[pyfunction]
    fn b_values_sel(fen: &str, ev: (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), depth: u32,
                    reply: (Option<usize>, String, bool, bool), follow: (Option<usize>, String, bool, bool))
                    -> PyResult<(Vec<String>, Vec<f64>, Vec<Vec<f64>>)> {
        let b = board(fen)?;
        let ev = evaluator(ev)?;
        let (ms, v0, lv) = search::b_values_sel(&b, &ev, depth, &sel(reply)?, &sel(follow)?);
        Ok((ms.iter().map(|m| m.uci()).collect(), v0, lv))
    }
    /// b_values_batch with selections (same outputs).
    #[pyfunction]
    #[pyo3(signature = (fens, ev_idx, evs, depth, reply, follow, threads=0))]
    fn b_values_sel_batch<'py>(py: Python<'py>, fens: Vec<String>, ev_idx: Vec<usize>,
                               evs: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)>, depth: u32,
                               reply: (Option<usize>, String, bool, bool), follow: (Option<usize>, String, bool, bool),
                               threads: usize) -> PyResult<(Vec<u32>, Vec<String>, Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        if fens.len() != ev_idx.len() {
            return Err(PyValueError::new_err("fens and ev_idx differ in length"));
        }
        let evs: Vec<Evaluator> = evs.into_iter().map(evaluator).collect::<PyResult<_>>()?;
        if ev_idx.iter().any(|&i| i >= evs.len()) {
            return Err(PyValueError::new_err("ev_idx out of range"));
        }
        let (rs, fs) = (sel(reply)?, sel(follow)?);
        let res = py.allow_threads(|| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| e.to_string())?;
            pool.install(|| run_batch_sel(&fens, &ev_idx, &evs, depth, rs, fs))
        }).map_err(PyValueError::new_err)?;
        let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let u32b = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        Ok((res.n_moves, res.moves, PyBytes::new_bound(py, &f32b(&res.v0)), PyBytes::new_bound(py, &u32b(&res.n)),
            PyBytes::new_bound(py, &f32b(&res.vals))))
    }

    /// Full width by alpha-beta below the first reply (design §3.12): same outputs as b_values_sel
    /// with full-width selections, bit for bit.
    #[pyfunction]
    #[pyo3(signature = (fen, ev, depth, order_min_d=2))]
    fn b_values_ab(fen: &str, ev: (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), depth: u32, order_min_d: u32)
                   -> PyResult<(Vec<String>, Vec<f64>, Vec<Vec<f64>>)> {
        if depth == 0 {
            return Err(PyValueError::new_err("depth must be at least 1"));
        }
        let b = board(fen)?;
        let ev = evaluator(ev)?;
        let (ms, v0, lv) = search::b_values_ab(&b, &ev, depth, order_min_d);
        Ok((ms.iter().map(|m| m.uci()).collect(), v0, lv))
    }
    /// b_values_ab for many positions (same outputs as b_values_batch).
    #[pyfunction]
    #[pyo3(signature = (fens, ev_idx, evs, depth, order_min_d=2, threads=0))]
    fn b_values_ab_batch<'py>(py: Python<'py>, fens: Vec<String>, ev_idx: Vec<usize>,
                              evs: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)>, depth: u32, order_min_d: u32,
                              threads: usize) -> PyResult<(Vec<u32>, Vec<String>, Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        if depth == 0 {
            return Err(PyValueError::new_err("depth must be at least 1"));
        }
        if fens.len() != ev_idx.len() {
            return Err(PyValueError::new_err("fens and ev_idx differ in length"));
        }
        let evs: Vec<Evaluator> = evs.into_iter().map(evaluator).collect::<PyResult<_>>()?;
        if ev_idx.iter().any(|&i| i >= evs.len()) {
            return Err(PyValueError::new_err("ev_idx out of range"));
        }
        let res = py.allow_threads(|| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| e.to_string())?;
            pool.install(|| run_batch_ab(&fens, &ev_idx, &evs, depth, order_min_d))
        }).map_err(PyValueError::new_err)?;
        let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let u32b = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        Ok((res.n_moves, res.moves, PyBytes::new_bound(py, &f32b(&res.v0)), PyBytes::new_bound(py, &u32b(&res.n)),
            PyBytes::new_bound(py, &f32b(&res.vals))))
    }

    /// search_b.b_leaf_phi for one position: (moves, leaf φ̃ per move in PHI order).
    #[pyfunction]
    #[pyo3(signature = (fen, ev, depth, k))]
    fn b_leaf_phi(fen: &str, ev: (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), depth: u32, k: Option<usize>)
                  -> PyResult<(Vec<String>, Vec<Vec<Vec<f64>>>)> {
        let b = board(fen)?;
        let ev = evaluator(ev)?;
        let (ms, lv) = search::b_leaf_phi(&b, &ev, depth, k);
        Ok((ms.iter().map(|m| m.uci()).collect(), lv.into_iter().map(|v| v.into_iter().map(|f| f.to_vec()).collect()).collect()))
    }
    /// Many positions in parallel. Returns (n_moves, moves, n bytes (u32), phi bytes (f32, rows of 20)).
    #[pyfunction]
    #[pyo3(signature = (fens, ev_idx, evs, depth, k, threads=0))]
    fn b_leaf_phi_batch<'py>(py: Python<'py>, fens: Vec<String>, ev_idx: Vec<usize>,
                             evs: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)>, depth: u32, k: Option<usize>,
                             threads: usize) -> PyResult<(Vec<u32>, Vec<String>, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        if fens.len() != ev_idx.len() {
            return Err(PyValueError::new_err("fens and ev_idx differ in length"));
        }
        let evs: Vec<Evaluator> = evs.into_iter().map(evaluator).collect::<PyResult<_>>()?;
        if ev_idx.iter().any(|&i| i >= evs.len()) {
            return Err(PyValueError::new_err("ev_idx out of range"));
        }
        let res = py.allow_threads(|| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| e.to_string())?;
            pool.install(|| run_leaf_batch(&fens, &ev_idx, &evs, depth, k))
        }).map_err(PyValueError::new_err)?;
        let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let u32b = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        Ok((res.n_moves, res.moves, PyBytes::new_bound(py, &u32b(&res.n)), PyBytes::new_bound(py, &f32b(&res.phi))))
    }

    #[pymodule]
    fn ecp_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add("PHI", features::PHI.to_vec())?;
        m.add("PSI", features::PSI.to_vec())?;
        m.add_function(wrap_pyfunction!(legal_moves, m)?)?;
        m.add_function(wrap_pyfunction!(legal_captures, m)?)?;
        m.add_function(wrap_pyfunction!(legal_after, m)?)?;
        m.add_function(wrap_pyfunction!(legal_after_null, m)?)?;
        m.add_function(wrap_pyfunction!(status, m)?)?;
        m.add_function(wrap_pyfunction!(phi, m)?)?;
        m.add_function(wrap_pyfunction!(root_balance, m)?)?;
        m.add_function(wrap_pyfunction!(move_features, m)?)?;
        m.add_function(wrap_pyfunction!(resolve_pv, m)?)?;
        m.add_function(wrap_pyfunction!(searched_moves, m)?)?;
        m.add_function(wrap_pyfunction!(np_argsort, m)?)?;
        m.add_function(wrap_pyfunction!(b_values, m)?)?;
        m.add_function(wrap_pyfunction!(b_values_batch, m)?)?;
        m.add_function(wrap_pyfunction!(b_leaf_phi, m)?)?;
        m.add_function(wrap_pyfunction!(select_moves, m)?)?;
        m.add_function(wrap_pyfunction!(b_values_sel, m)?)?;
        m.add_function(wrap_pyfunction!(b_values_sel_batch, m)?)?;
        m.add_function(wrap_pyfunction!(b_leaf_phi_batch, m)?)?;
        m.add_function(wrap_pyfunction!(b_values_ab, m)?)?;
        m.add_function(wrap_pyfunction!(b_values_ab_batch, m)?)?;
        Ok(())
    }
}
