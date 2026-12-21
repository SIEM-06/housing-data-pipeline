# MLflow runs

Exported from the local MLflow store (`mlruns/mlflow.db`, experiment `housing-price`) for the latest pipeline run. Browse all runs with `make mlflow-ui`. Do not edit by hand.

| Run | Split | Val MAE | Test MAE | Test MAPE | Test R² | Fit (s) | MLflow run id |
|---|---|---|---|---|---|---|---|
| lightgbm__time | time | $63,950 | $72,098 | 12.6% | 0.889 | 4.7 | `55053b3d` |
| hist_gradient_boosting__time | time | $64,336 | $72,467 | 12.7% | 0.891 | 5.3 | `493b1bfb` |
| xgboost__time | time | $63,607 | $73,172 | 12.7% | 0.884 | 5.1 | `a50e9631` |
| ridge__time | time | $82,012 | $89,726 | 15.2% | 0.819 | 0.1 | `15da2232` |
| hist_gradient_boosting_no_location__time | time | $114,848 | $119,668 | 21.8% | 0.748 | 53.1 | `5e37c497` |
| zipcode_median_baseline__time | time | $150,719 | $157,791 | 25.6% | 0.342 | 0.0 | `290f10ce` |
| mean_baseline__time | time | $219,715 | $224,421 | 41.6% | -0.062 | 0.0 | `200fffce` |
| lightgbm__random | random | $61,393 | $63,868 | 11.8% | 0.898 | 164.2 | `42eba5be` |
| hist_gradient_boosting__random | random | $62,712 | $64,574 | 11.9% | 0.886 | 9.4 | `bb142c04` |
| xgboost__random | random | $61,005 | $64,650 | 11.8% | 0.888 | 5.5 | `635656bf` |
| ridge__random | random | $80,592 | $83,663 | 15.1% | 0.851 | 0.0 | `de6cfe3c` |
| hist_gradient_boosting_no_location__random | random | $112,185 | $113,500 | 21.8% | 0.732 | 4.7 | `4041bafd` |
| zipcode_median_baseline__random | random | $158,062 | $157,874 | 27.1% | 0.382 | 0.0 | `c2219919` |
| mean_baseline__random | random | $225,165 | $227,147 | 44.1% | -0.046 | 0.0 | `c82a596a` |
