//! b_lines_sel must give exactly b_values_sel's values (the lines only add explanation).
use ecp_core::board::Board;
use ecp_core::features::{N_PHI, N_PSI};
use ecp_core::search::{b_lines_sel, b_values_sel, Evaluator, Rank, Sel};

fn ev() -> Evaluator {
    let mut e = Evaluator { phi_mean: [0.0; N_PHI], phi_scale: [0.0; N_PHI], psi_mean: [0.0; N_PSI], psi_scale: [0.0; N_PSI] };
    for i in 0..N_PHI {
        e.phi_scale[i] = 0.3 + 0.07 * i as f64 * if i % 3 == 0 { -1.0 } else { 1.0 };
        e.phi_mean[i] = 0.01 * i as f64;
    }
    for i in 0..N_PSI {
        e.psi_scale[i] = 0.1 * (i % 5) as f64;
    }
    e
}

#[test]
fn lines_match_values() {
    let fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
        "r2q1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2Q1RK1 w - - 4 8",
        "8/5k2/3p4/1p1Pp2p/pP2Pp1P/P4P1K/8/8 b - - 99 50",
        "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
    ];
    let reply = Sel { k: Some(6), rank: Rank::Danger, reduce: true, calibrate: true };
    let follow = Sel { k: Some(12), rank: Rank::Value, reduce: false, calibrate: false };
    let e = ev();
    for fen in fens {
        let b = Board::from_fen(fen).unwrap();
        for depth in 1..=3 {
            let (m1, v1, l1) = b_values_sel(&b, &e, depth, &reply, &follow);
            let (m2, v2, l2, lines) = b_lines_sel(&b, &e, depth, &reply, &follow);
            assert_eq!(m1, m2);
            assert_eq!(v1, v2);
            assert_eq!(l1, l2, "{fen} depth {depth}");
            for (lv, line) in l2.iter().zip(&lines) {
                assert_eq!(lv.is_empty(), line.is_empty());
            }
        }
    }
}
