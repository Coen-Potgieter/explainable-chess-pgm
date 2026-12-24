# Explanation drivers (r2_v3r_six, validation)

`top3_driver`: share of positions where the feature is among the three largest |w·(x_played − mean over legal moves)|. `varies`: share of positions where the feature differs between the played move and some other legal move. Weights on standardised features, posterior mean.

| feature               |   mean_abs_w |   varies |   top3_driver |   mean_abs_contrib |
|:----------------------|-------------:|---------:|--------------:|-------------------:|
| s_swing               |       3.6242 |   0.931  |        0.8171 |             1.7195 |
| s_material            |       3.4266 |   0.7153 |        0.2832 |             0.6717 |
| s_mobility            |       0.4998 |   0.9966 |        0.2291 |             0.206  |
| s_undeveloped         |       0.5764 |   0.6641 |        0.1759 |             0.1636 |
| s_threat              |       0.3976 |   0.8729 |        0.1589 |             0.1767 |
| m_pop_band            |       0.5728 |   0.1676 |        0.148  |             0.5143 |
| m_is_capture          |       0.2932 |   0.7112 |        0.1188 |             0.1969 |
| m_responds_last       |       0.1341 |   0.8272 |        0.0898 |             0.1245 |
| m_piece_rook          |       0.1634 |   0.7429 |        0.0871 |             0.0809 |
| m_piece_knight        |       0.1397 |   0.6779 |        0.0783 |             0.0795 |
| m_piece_king          |       0.1826 |   0.8969 |        0.0717 |             0.0904 |
| m_is_recapture        |       0.0906 |   0.1109 |        0.0669 |             0.0836 |
| m_center_pawn         |       0.0548 |   0.5036 |        0.0657 |             0.072  |
| m_is_check            |       0.1402 |   0.4489 |        0.0574 |             0.0814 |
| s_king_pawn_dist_end  |       0.1923 |   0.1783 |        0.0532 |             0.0444 |
| s_king_pressure       |       0.2889 |   0.8935 |        0.0476 |             0.0687 |
| m_piece_bishop        |       0.2487 |   0.6597 |        0.0471 |             0.0671 |
| m_piece_queen         |       0.1927 |   0.6478 |        0.0426 |             0.0577 |
| s_rook_files          |       0.3001 |   0.5365 |        0.0378 |             0.0542 |
| m_forfeits_castling   |       0.138  |   0.3243 |        0.0369 |             0.0515 |
| s_passed              |       0.5757 |   0.3141 |        0.0342 |             0.0471 |
| s_king_shield         |       0.2788 |   0.8719 |        0.0334 |             0.0517 |
| s_opp_mobility        |       0.4041 |   0.9608 |        0.0264 |             0.0598 |
| m_castles             |       0.1449 |   0.108  |        0.0252 |             0.0776 |
| m_knight_rim          |       0.1433 |   0.5551 |        0.0179 |             0.0471 |
| m_early_queen         |       0.0456 |   0.2827 |        0.0174 |             0.0357 |
| s_mate_threat         |       0.1796 |   0.0444 |        0.0168 |             0.022  |
| s_outposts            |       0.1251 |   0.1434 |        0.0158 |             0.0167 |
| s_king_centre_mid     |       0.2208 |   0.4909 |        0.0123 |             0.0177 |
| m_advance             |       0.1052 |   0.9629 |        0.0119 |             0.0485 |
| s_king_centre_end     |       0.0598 |   0.1632 |        0.0116 |             0.01   |
| m_pins                |       0.0958 |   0.4189 |        0.0098 |             0.0143 |
| m_retreat             |       0.0522 |   0.7908 |        0.0097 |             0.0273 |
| s_center_control      |       0.1034 |   0.9711 |        0.009  |             0.0474 |
| s_rook_seventh_active |       0.0872 |   0.1289 |        0.0072 |             0.0094 |
| m_pop_gap             |       0.0329 |   0.1665 |        0.0068 |             0.0234 |
| s_king_exposure_q     |       0.1082 |   0.47   |        0.0047 |             0.0051 |
| s_mated               |       0.0857 |   0.0054 |        0.0043 |             0.0208 |
| s_simplify            |       2.7799 |   0.2066 |        0.0037 |             0.0262 |
| s_bishop_pair         |       0.1571 |   0.0656 |        0.0033 |             0.0129 |
| s_doubled             |       0.1411 |   0.1649 |        0.0028 |             0.0218 |
| m_underpromotes       |       0.1052 |   0.0073 |        0.0013 |             0.004  |
| m_promotes            |       0.0241 |   0.0073 |        0.0011 |             0.0038 |
| s_minor_x_locks       |       0.0613 |   0.1929 |        0.0003 |             0.0025 |
| s_isolated            |       0.1434 |   0.3881 |        0.0002 |             0.0106 |
| s_minor_x_pawns       |       0.1115 |   0.4379 |        0.0001 |             0.0134 |
| s_minor_balance       |       0.0702 |   0.2733 |        0      |             0.0066 |

## Weight shift when a feature is dropped (per band × phase MLE)

- **s_doubled** (own weight by phase [-0.289000004529953, 0.08100000023841858, -0.03500000014901161, -0.032999999821186066, -0.1679999977350235, -0.164000004529953]): s_isolated 0.0392, s_material 0.0332, m_is_capture 0.0256, s_bishop_pair 0.0227, s_swing 0.0182
- **s_minor_balance** (own weight by phase [-0.10700000077486038, -0.020999999716877937, -0.017000000923871994, -0.017000000923871994, 0.01899999938905239, -0.04399999976158142]): s_minor_x_pawns 0.0303, s_material 0.0087, s_bishop_pair 0.0052, s_swing 0.0051, s_opp_mobility 0.005
- **s_minor_x_locks** (own weight by phase [0.017999999225139618, -0.029999999329447746, -0.06400000303983688, -0.03700000047683716, 0.004999999888241291, -0.027000000700354576]): s_minor_x_pawns 0.0119, s_material 0.0053, s_minor_balance 0.0045, s_simplify 0.0019, s_opp_mobility 0.0018
- **s_minor_x_pawns** (own weight by phase [-0.06700000166893005, -0.008999999612569809, -0.012000000104308128, -0.009999999776482582, 0.003000000026077032, -0.04800000041723251]): s_minor_balance 0.0309, s_material 0.0099, s_swing 0.007, s_bishop_pair 0.0051, s_opp_mobility 0.0049
- **m_pop_gap** (own weight by phase [-0.13600000739097595, 0.0, 0.0, -0.0, 0.0, -0.0]): s_material 0.0117, m_pop_band 0.0088, s_swing 0.0066, s_opp_mobility 0.006, s_simplify 0.0046
- **s_king_exposure_q** (own weight by phase [0.009999999776482582, -0.012000000104308128, -0.041999999433755875, 0.10899999737739563, 0.10599999874830246, -0.039000000804662704]): s_king_centre_mid 0.0074, s_king_pressure 0.0071, s_material 0.0069, s_mobility 0.0064, s_king_centre_end 0.0057

