# Two-stage vs joint fit of the depth mixture (M9 data)

Joint: r, v, τ, π fitted together (M9). Two-stage: v frozen at the depth-0 fit; r, τ, π refitted. 'proxy-free leaves': swing, threat and mate_threat ignored at the leaves. gain = NLL improvement over d0 (positive = better), 90% interval resampling games. Per-band weights, M9's validation subsample.

| model                           |    nll |   top1 |   gain_vs_d0 |       lo |       hi |   tau_mean |   depth1_share_mean |
|:--------------------------------|-------:|-------:|-------------:|---------:|---------:|-----------:|--------------------:|
| d0                              | 2.2443 | 0.3499 |     nan      | nan      | nan      |   nan      |            nan      |
| d1 joint                        | 2.2221 | 0.3594 |       0.0222 |   0.008  |   0.0369 |     0.5544 |            nan      |
| mix joint                       | 2.1712 | 0.3617 |       0.0731 |   0.0631 |   0.0837 |     0.5509 |              0.5424 |
| d1 two-stage                    | 2.2871 | 0.3447 |      -0.0428 |  -0.0597 |  -0.0254 |     0.5703 |            nan      |
| mix two-stage                   | 2.1897 | 0.3599 |       0.0545 |   0.0463 |   0.0635 |     0.0653 |              0.4067 |
| d1 two-stage proxy-free leaves  | 2.5618 | 0.295  |      -0.3175 |  -0.3395 |  -0.2962 |     1.784  |            nan      |
| mix two-stage proxy-free leaves | 2.2267 | 0.3519 |       0.0175 |   0.0129 |   0.0223 |     0.0548 |              0.1399 |

