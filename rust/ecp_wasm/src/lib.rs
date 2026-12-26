//! The final model's lookahead (variant B, docs/design.md §3.10-3.11) for the browser demo.
//!
//! `search(fen, ev)` runs the three searches of the final model (`d1/d2/d3_rd6c_fv12`: replies =
//! forcing + the 6 most dangerous quiet replies, the rest reduced and calibrated; our follow-ups =
//! forcing + the 12 best quiet moves by static value) for one position with one evaluator, and
//! returns JSON: legal moves (python-chess order), v0, and per depth the leaf values per move and
//! the line behind each move's lowest leaf. Same code as the native extension (ecp_core), so the
//! values are identical (scripts/check_wasm.mjs).

use ecp_core::board::Board;
use ecp_core::features::{N_PHI, N_PSI};
use ecp_core::search::{b_lines_sel, Evaluator, Rank, Sel};
use wasm_bindgen::prelude::*;

const REPLY: Sel = Sel { k: Some(6), rank: Rank::Danger, reduce: true, calibrate: true };
const FOLLOW: Sel = Sel { k: Some(12), rank: Rank::Value, reduce: false, calibrate: false };

fn evaluator(ev: &[f64]) -> Result<Evaluator, String> {
    if ev.len() != 2 * N_PHI + 2 * N_PSI {
        return Err(format!("evaluator needs {} numbers, got {}", 2 * N_PHI + 2 * N_PSI, ev.len()));
    }
    let mut e = Evaluator { phi_mean: [0.0; N_PHI], phi_scale: [0.0; N_PHI], psi_mean: [0.0; N_PSI], psi_scale: [0.0; N_PSI] };
    e.phi_mean.copy_from_slice(&ev[..N_PHI]);
    e.phi_scale.copy_from_slice(&ev[N_PHI..2 * N_PHI]);
    e.psi_mean.copy_from_slice(&ev[2 * N_PHI..2 * N_PHI + N_PSI]);
    e.psi_scale.copy_from_slice(&ev[2 * N_PHI + N_PSI..]);
    Ok(e)
}

fn num(x: f64) -> String {
    if x.is_finite() { format!("{x:?}") } else { "null".into() }
}

fn list<T, F: Fn(&T) -> String>(v: &[T], f: F) -> String {
    format!("[{}]", v.iter().map(f).collect::<Vec<_>>().join(","))
}

/// JSON {"moves": [...], "v0": [...], "depths": [{"n": [...], "vals": [[...] per move], "lines": [[uci...] per move]}]}
pub fn search_json(fen: &str, ev: &[f64], max_depth: u32) -> Result<String, String> {
    let b = Board::from_fen(fen)?;
    let e = evaluator(ev)?;
    let mut moves = String::new();
    let mut v0s = String::new();
    let mut depths = Vec::new();
    for d in 1..=max_depth {
        let (ms, v0, leaves, lines) = b_lines_sel(&b, &e, d, &REPLY, &FOLLOW);
        if d == 1 {
            moves = list(&ms, |m| format!("\"{}\"", m.uci()));
            v0s = list(&v0, |&x| num(x));
        }
        let vals = list(&leaves, |lv| list(lv, |&x| num(x)));
        let ls = list(&lines, |l| list(l, |m| format!("\"{}\"", m.uci())));
        depths.push(format!("{{\"vals\":{vals},\"lines\":{ls}}}"));
    }
    Ok(format!("{{\"moves\":{moves},\"v0\":{v0s},\"depths\":[{}]}}", depths.join(",")))
}

#[wasm_bindgen]
pub fn search(fen: &str, ev: &[f64], max_depth: u32) -> Result<String, JsError> {
    search_json(fen, ev, max_depth).map_err(|e| JsError::new(&e))
}
