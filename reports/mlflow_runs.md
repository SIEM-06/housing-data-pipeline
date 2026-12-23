# MLflow runs

Exported from the local MLflow store (`mlruns/mlflow.db`, experiment `housing-price`) for the latest pipeline run. Browse all runs with `make mlflow-ui`. Do not edit by hand.

| Run | Split | Val MAE | Test MAE | Test MAPE | Test R² | Fit (s) | MLflow run id |
|---|---|---|---|---|---|---|---|
| blend__time | time | $61,742 | $67,384 | 12.0% | 0.899 | 10.3 | `e1c1ce0d` |
| lightgbm__time | time | $61,957 | $67,560 | 12.1% | 0.900 | 4.1 | `c60e26c3` |
| xgboost__time | time | $62,128 | $67,835 | 12.0% | 0.896 | 5.5 | `467bdca0` |
| hist_gradient_boosting__time | time | $62,318 | $68,350 | 12.2% | 0.894 | 6.8 | `e4aa52ca` |
| ridge__time | time | $66,826 | $72,396 | 12.6% | 0.885 | 0.1 | `d9c1d1ca` |
| blend_no_comps__time | time | $63,173 | $72,694 | 12.6% | 0.884 | 6.7 | `0d545c24` |
| hist_gradient_boosting_no_location__time | time | $114,848 | $119,668 | 21.8% | 0.748 | 2.4 | `7ab06f32` |
| zipcode_median_baseline__time | time | $150,719 | $157,791 | 25.6% | 0.342 | 0.0 | `028e6924` |
| mean_baseline__time | time | $219,715 | $224,421 | 41.6% | -0.062 | 0.0 | `01600a70` |
| blend_no_comps__random | random | $61,021 | $63,291 | 11.7% | 0.896 | 4.3 | `21964698` |
| blend__random | random | $61,178 | $63,696 | 11.6% | 0.884 | 4.2 | `8e859f72` |
| lightgbm__random | random | $61,636 | $63,775 | 11.7% | 0.888 | 2.2 | `14777115` |
| xgboost__random | random | $61,552 | $64,359 | 11.7% | 0.879 | 6.5 | `68ec488f` |
| hist_gradient_boosting__random | random | $62,867 | $65,279 | 11.9% | 0.876 | 2.8 | `52b4dc37` |
| ridge__random | random | $66,397 | $69,790 | 12.8% | 0.892 | 0.1 | `b41ec3ba` |
| hist_gradient_boosting_no_location__random | random | $112,185 | $113,500 | 21.8% | 0.732 | 2.0 | `bd6f982d` |
| zipcode_median_baseline__random | random | $158,062 | $157,874 | 27.1% | 0.382 | 0.0 | `b1c85517` |
| mean_baseline__random | random | $225,165 | $227,147 | 44.1% | -0.046 | 0.0 | `e0d22404` |
