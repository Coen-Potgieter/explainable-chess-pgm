# Explanation drivers (r2f_v3f_six, validation)

`top3_driver`: share of positions where the feature is among the three largest |w·(x_played − mean over legal moves)|. `varies`: share of positions where the feature differs between the played move and some other legal move. Weights on standardised features, posterior mean.

| feature               |   mean_abs_w |   varies |   top3_driver |   mean_abs_contrib |
|:----------------------|-------------:|---------:|--------------:|-------------------:|
| s_swing               |       3.6145 |   0.931  |        0.815  |             1.7179 |
| s_material            |       3.4841 |   0.7153 |        0.2834 |             0.6727 |
| s_mobility            |       0.6295 |   0.9966 |        0.243  |             0.2185 |
| s_undeveloped         |       0.5626 |   0.6641 |        0.1764 |             0.1645 |
| s_threat              |       0.3909 |   0.8729 |        0.1547 |             0.1745 |
| m_pop_band            |       0.6041 |   0.1676 |        0.1479 |             0.5121 |
| m_is_capture          |       0.298  |   0.7112 |        0.1179 |             0.1995 |
| m_responds_last       |       0.1382 |   0.8272 |        0.0929 |             0.1302 |
| m_piece_rook          |       0.1613 |   0.7429 |        0.0861 |             0.0808 |
| m_piece_knight        |       0.1345 |   0.6779 |        0.0768 |             0.0785 |
| m_is_recapture        |       0.0937 |   0.1109 |        0.0668 |             0.0854 |
| m_center_pawn         |       0.0567 |   0.5036 |        0.0666 |             0.0734 |
| m_piece_king          |       0.1807 |   0.8969 |        0.0649 |             0.0894 |
| m_is_check            |       0.1374 |   0.4489 |        0.0565 |             0.0799 |
| m_piece_bishop        |       0.2509 |   0.6597 |        0.0477 |             0.067  |
| s_king_engaged_end    |       0.2096 |   0.1615 |        0.0475 |             0.0379 |
| s_king_pawn_dist_end  |       0.176  |   0.1783 |        0.0449 |             0.0393 |
| m_piece_queen         |       0.1946 |   0.6478 |        0.0418 |             0.0572 |
| s_rook_files          |       0.293  |   0.5365 |        0.0387 |             0.0562 |
| m_forfeits_castling   |       0.1366 |   0.3243 |        0.0367 |             0.0516 |
| s_passed              |       0.5747 |   0.3141 |        0.0337 |             0.047  |
| s_king_shield         |       0.2608 |   0.8719 |        0.0305 |             0.0514 |
| s_opp_mobility        |       0.4128 |   0.9608 |        0.0265 |             0.0597 |
| m_castles             |       0.1467 |   0.108  |        0.0252 |             0.0769 |
| s_king_pressure       |       0.2079 |   0.8935 |        0.0245 |             0.0539 |
| m_knight_rim          |       0.1466 |   0.5551 |        0.0183 |             0.0481 |
| m_early_queen         |       0.0468 |   0.2827 |        0.0176 |             0.0359 |
| s_mate_threat         |       0.1849 |   0.0444 |        0.017  |             0.0228 |
| s_outposts            |       0.1188 |   0.1434 |        0.0149 |             0.0158 |
| s_king_centre_mid     |       0.1961 |   0.4909 |        0.012  |             0.0162 |
| m_retreat             |       0.0519 |   0.7908 |        0.0098 |             0.0263 |
| m_pins                |       0.0976 |   0.4189 |        0.0095 |             0.0139 |
| m_advance             |       0.098  |   0.9629 |        0.0088 |             0.0467 |
| s_rook_seventh_active |       0.0865 |   0.1289 |        0.0072 |             0.0092 |
| s_bishop_pair         |       0.198  |   0.0656 |        0.0071 |             0.017  |
| m_pop_gap             |       0.0271 |   0.1665 |        0.0067 |             0.0229 |
| s_mated               |       0.0906 |   0.0054 |        0.0062 |             0.0214 |
| s_center_control      |       0.0978 |   0.9711 |        0.0056 |             0.0455 |
| s_simplify            |       2.8363 |   0.2066 |        0.0037 |             0.0261 |
| s_king_centre_end     |       0.0501 |   0.1632 |        0.0037 |             0.0042 |
| s_doubled             |       0.1355 |   0.1649 |        0.0022 |             0.0204 |
| m_underpromotes       |       0.1126 |   0.0073 |        0.0015 |             0.0044 |
| m_promotes            |       0.0288 |   0.0073 |        0.0014 |             0.0048 |
| s_isolated            |       0.1408 |   0.3881 |        0.0002 |             0.0104 |

## Weight shift when a feature is dropped (per band × phase MLE)

- **s_king_engaged_end** (own weight by phase [-0.0, -0.08500000089406967, -0.03400000184774399, 0.09600000083446503, 0.1509999930858612, 0.2759999930858612]): s_mobility 0.0913, s_king_pressure 0.0724, s_king_centre_end 0.0258, s_material 0.0254, s_king_pawn_dist_end 0.0207

