# German Day-Ahead Power Price Forecasting (Julia)

![Julia](https://img.shields.io/badge/Language-Julia-purple?style=flat&logo=julia) ![Data](https://img.shields.io/badge/Data-ENTSO--E%20DE--LU-blue)

## Takeaways

* Both models beat the naive benchmarks by about 35 % in RMSE. The neural net beats ridge, but only by a small margin.
* Both have a **positive bias** (they under-predict): 2026-H1 traded above the 2023 to 2025 level. This **non-stationarity** is the main source of error, more than model choice.
* Neither model gets the price spikes right (see the scatter plots).

![Ridge dashboard](plots/ridge_regression_dashboard.png)
![Neural network dashboard](plots/neural_network_dashboard.png)

## How to run

```bash
# 1) Data: either fetch real data (needs a free ENTSO-E API key) …
jupyter notebook data/data.ipynb
# … or generate synthetic data with the same columns
python data/create_dummy_csv.py

# 2) Julia environment (once)
julia --project=. -e 'using Pkg; Pkg.instantiate()'

# 3) Run
julia --project=. energy_price_predictions.jl
```

Figures are written to `plots/`. Random seeds are fixed, so runs are reproducible.