# Explanation drivers (new_v3_six, validation)

`top3_driver`: share of positions where the feature is among the three largest |w·(x_played − mean over legal moves)|. `varies`: share of positions where the feature differs between the played move and some other legal move. Weights on standardised features, posterior mean.

| feature              |   mean_abs_w |   varies |   top3_driver |   mean_abs_contrib |
|:---------------------|-------------:|---------:|--------------:|-------------------:|
| s_swing              |       3.6262 |   0.931  |        0.8109 |             1.7179 |
| s_material           |       3.468  |   0.7153 |        0.2835 |             0.6744 |
| s_mobility           |       0.6465 |   0.9966 |        0.2402 |             0.222  |
| s_undeveloped        |       0.5697 |   0.6641 |        0.1727 |             0.166  |
| s_threat             |       0.3864 |   0.8729 |        0.1562 |             0.1753 |
| m_pop_band           |       0.6401 |   0.1676 |        0.1488 |             0.5667 |
| m_is_capture         |       0.2935 |   0.7112 |        0.1155 |             0.1952 |
| m_responds_last      |       0.1334 |   0.8272 |        0.0908 |             0.1269 |
| m_piece_rook         |       0.1634 |   0.7429 |        0.0867 |             0.0813 |
| m_piece_knight       |       0.1374 |   0.6779 |        0.0767 |             0.0812 |
| m_is_recapture       |       0.0936 |   0.1109 |        0.0665 |             0.0855 |
| m_piece_king         |       0.1819 |   0.8969 |        0.0654 |             0.0898 |
| m_center_pawn        |       0.0545 |   0.5036 |        0.0644 |             0.0726 |
| m_is_check           |       0.1354 |   0.4489 |        0.0557 |             0.0796 |
| s_king_exposure      |       0.1927 |   0.6943 |        0.0527 |             0.0438 |
| m_piece_bishop       |       0.2471 |   0.6597 |        0.0476 |             0.0682 |
| s_king_pawn_dist_end |       0.171  |   0.1783 |        0.0446 |             0.0386 |
| m_piece_queen        |       0.1896 |   0.6478 |        0.0409 |             0.0566 |
| s_rook_files         |       0.2912 |   0.5365 |        0.0392 |             0.0565 |
| m_forfeits_castling  |       0.1378 |   0.3243 |        0.037  |             0.0517 |
| s_passed             |       0.5698 |   0.3141 |        0.0332 |             0.0466 |
| s_king_shield        |       0.2571 |   0.8719 |        0.0299 |             0.0508 |
| m_pop_strong         |       0.0687 |   0.1221 |        0.0286 |             0.0434 |
| s_opp_mobility       |       0.4124 |   0.9608 |        0.0262 |             0.0602 |
| m_castles            |       0.146  |   0.108  |        0.0252 |             0.0778 |
| s_king_pressure      |       0.2125 |   0.8935 |        0.0245 |             0.0549 |
| m_early_queen        |       0.0446 |   0.2827 |        0.0173 |             0.0352 |
| s_mate_threat        |       0.1777 |   0.0444 |        0.0169 |             0.0214 |
| s_outposts           |       0.1166 |   0.1434 |        0.0148 |             0.0156 |
| m_knight_rim         |       0.1342 |   0.5551 |        0.0137 |             0.0447 |
| s_king_centre_mid    |       0.1984 |   0.4909 |        0.0114 |             0.0172 |
| m_retreat            |       0.0523 |   0.7908 |        0.0103 |             0.0272 |
| m_pins               |       0.099  |   0.4189 |        0.0095 |             0.014  |
| m_advance            |       0.0981 |   0.9629 |        0.0089 |             0.0455 |
| s_rook_seventh       |       0.0854 |   0.1694 |        0.0065 |             0.0095 |
| s_bishop_pair        |       0.1688 |   0.0656 |        0.0049 |             0.0152 |
| s_mated              |       0.0862 |   0.0054 |        0.0046 |             0.02   |
| s_center_control     |       0.0894 |   0.9711 |        0.004  |             0.0419 |
| s_simplify           |       2.7787 |   0.2066 |        0.0038 |             0.0261 |
| s_king_centre_end    |       0.0315 |   0.1632 |        0.0036 |             0.0039 |
| s_doubled            |       0.1324 |   0.1649 |        0.0021 |             0.02   |
| m_promotes           |       0.0291 |   0.0073 |        0.0015 |             0.0051 |
| m_underpromotes      |       0.1073 |   0.0073 |        0.0015 |             0.0042 |
| m_creates_fork       |       0.0263 |   0.175  |        0.0008 |             0.0058 |
| s_bad_bishop         |       0.1493 |   0.6012 |        0.0002 |             0.0086 |
| s_isolated           |       0.1565 |   0.3881 |        0.0002 |             0.0118 |
| s_bishop_vs_knight   |       0.0471 |   0.0225 |        0      |             0.0009 |

