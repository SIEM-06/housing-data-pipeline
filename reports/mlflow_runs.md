# MLflow runs

Exported from the local MLflow store (`mlruns/mlflow.db`, experiment `istanbul-asking-price`) for the latest pipeline run. Browse all runs with `make mlflow-ui`. Do not edit by hand.

| Run | Split | Val MAE (TL) | Test MAE (TL) | Median error | Test R² | Fit (s) | Id |
|---|---|---|---|---|---|---|---|
| lightgbm__neighbourhood | neighbourhood | 3,687,738 | 2,843,262 | 17.1% | 0.670 | 2.4 | `3f0649ee` |
| xgboost__neighbourhood | neighbourhood | 3,638,201 | 2,858,088 | 17.0% | 0.657 | 3.1 | `18478f7a` |
| ridge__neighbourhood | neighbourhood | 3,789,922 | 3,057,388 | 19.2% | 0.647 | 0.5 | `1e88a67c` |
| comparables_only__neighbourhood | neighbourhood | 3,789,009 | 3,135,083 | 20.3% | 0.678 | 0.0 | `5a53499b` |
| xgboost_no_comps__neighbourhood | neighbourhood | 4,025,498 | 3,251,246 | 19.1% | 0.555 | 2.7 | `a0a497fe` |
| xgboost_no_location__neighbourhood | neighbourhood | 4,339,050 | 4,014,057 | 26.7% | 0.520 | 1.9 | `ac080c85` |
| neighbourhood_median__neighbourhood | neighbourhood | 4,285,862 | 4,133,322 | 29.2% | 0.484 | 0.0 | `f293de92` |
| city_median__neighbourhood | neighbourhood | 6,168,485 | 5,286,666 | 40.5% | 0.198 | 0.0 | `a5412d59` |
| lightgbm__office | office | 2,402,144 | 2,015,693 | 12.9% | 0.836 | 2.2 | `93e61b43` |
| xgboost__office | office | 2,388,794 | 2,022,625 | 13.0% | 0.830 | 2.9 | `bdf1067e` |
| xgboost_no_comps__office | office | 2,434,438 | 2,102,485 | 13.9% | 0.823 | 1.8 | `7a17551f` |
| ridge__office | office | 2,605,889 | 2,234,544 | 15.6% | 0.803 | 0.6 | `03d617a4` |
| comparables_only__office | office | 2,829,145 | 2,348,524 | 15.5% | 0.788 | 0.0 | `4bdeb2d5` |
| neighbourhood_median__office | office | 3,596,514 | 3,194,887 | 23.6% | 0.672 | 0.0 | `456e19b1` |
| xgboost_no_location__office | office | 4,184,655 | 3,716,336 | 26.9% | 0.555 | 1.6 | `99e9d713` |
| city_median__office | office | 5,812,664 | 5,011,474 | 40.0% | 0.207 | 0.0 | `7a43429e` |
| xgboost__random | random | 2,255,047 | 2,044,221 | 12.2% | 0.803 | 2.9 | `2e22b7fc` |
| lightgbm__random | random | 2,273,340 | 2,074,101 | 12.1% | 0.784 | 2.2 | `df415f4d` |
| xgboost_no_comps__random | random | 2,288,407 | 2,130,321 | 12.9% | 0.806 | 2.9 | `bbd4dcb7` |
| ridge__random | random | 2,533,607 | 2,288,937 | 14.4% | 0.774 | 0.4 | `4a6ab4b3` |
| comparables_only__random | random | 2,653,240 | 2,385,967 | 14.3% | 0.744 | 0.0 | `89b92963` |
| neighbourhood_median__random | random | 3,576,129 | 3,302,461 | 22.1% | 0.654 | 0.0 | `68d90b00` |
| xgboost_no_location__random | random | 4,356,878 | 3,880,128 | 25.8% | 0.591 | 2.3 | `32db58fe` |
| city_median__random | random | 6,141,169 | 5,581,463 | 39.9% | 0.147 | 0.0 | `8fe6fd29` |
