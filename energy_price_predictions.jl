# Day-ahead price forecasting: naive benchmarks, ridge regression and a neural net.
# Run from the repo root:
#   julia --project=. -e 'using Pkg; Pkg.instantiate()'   # once
#   julia --project=. energy_price_predictions.jl

include("src/data.jl")
include("src/models.jl")
include("src/metrics.jl")
include("src/plots.jl")

set_theme!()
mkpath(joinpath(@__DIR__, "plots"))

# Data
df = load_hourly()
add_price_lags!(df; lags = (24, 168))

feature_cols = filter(c -> c ∉ (LABEL_COL, :timestamp), propertynames(df))
y_raw = Float64.(df[!, LABEL_COL])
X_raw = Matrix{Float64}(df[!, feature_cols])

tr, va, te = split_indices(df.timestamp)
println("Train: $(df.timestamp[tr[1]]) – $(df.timestamp[tr[end]])  ($(length(tr)) h)")
println("Val:   $(df.timestamp[va[1]]) – $(df.timestamp[va[end]])  ($(length(va)) h)")
println("Test:  $(df.timestamp[te[1]]) – $(df.timestamp[te[end]])  ($(length(te)) h)")

xs = Scaler(X_raw[tr, :]);  ys = TargetScaler(y_raw[tr])
X_tr, X_va, X_te = (standardize(xs, X_raw[i, :]) for i in (tr, va, te))
y_tr, y_va       = standardize(ys, y_raw[tr]), standardize(ys, y_raw[va])
y_te             = y_raw[te]
ts_te            = df.timestamp[te]

# Benchmarks
naive_24  = Float64.(df.price_lag_24h[te])    # same hour, previous day
naive_168 = Float64.(df.price_lag_168h[te])   # same hour, previous week

# Ridge regression
λ_star = select_lambda(X_tr, y_tr, X_va, y_va)
β = fit_ridge(vcat(X_tr, X_va), vcat(y_tr, y_va), λ_star)  # refit on train and val
ŷ_ridge = destandardize(ys, predict_ridge(β, X_te))

println("\nRidge: λ* = $(round(λ_star, sigdigits = 3)) (chosen on validation set)")
println("Largest standardised coefficients:")
for i in sortperm(abs.(β[2:end]), rev = true)[1:8]
    println("  $(rpad(string(feature_cols[i]), 26)) $(round(β[i+1], digits = 3))")
end

# Neural network
println("\nTraining neural network …")
mlp, train_hist, val_hist, best_epoch = train_mlp(X_tr, y_tr, X_va, y_va;
                                                  hidden = 16, epochs = 40, lr = 0.001, seed = 42)
ŷ_nn = destandardize(ys, forward(mlp, X_te))

# Evaluation
results = ["Naive: same hour yesterday"  => metrics(y_te, naive_24),
           "Naive: same hour last week"  => metrics(y_te, naive_168),
           "Ridge regression"            => metrics(y_te, ŷ_ridge),
           "Neural network (1×16 ReLU)"  => metrics(y_te, ŷ_nn)]
print_metrics_table(results)

# Dashboards
ridge_dash = dashboard(
    plot_predictions(ts_te, y_te, ŷ_ridge, naive_24, "Ridge"),
    plot_scatter(y_te, ŷ_ridge),
    plot_residual_histogram(y_te .- ŷ_ridge),
    plot_top_features(feature_cols, β);
    title = "Ridge regression  (λ* = $(round(λ_star, sigdigits = 3)), test: 2026-H1)")
savefig(ridge_dash, joinpath(@__DIR__, "plots", "ridge_regression_dashboard.png"))

nn_dash = dashboard(
    plot_predictions(ts_te, y_te, ŷ_nn, naive_24, "Neural net"),
    plot_scatter(y_te, ŷ_nn),
    plot_residual_histogram(y_te .- ŷ_nn),
    plot_loss_curves(train_hist, val_hist, best_epoch);
    title = "Neural network  (16 ReLU units, SGD, early stopping; test: 2026-H1)")
savefig(nn_dash, joinpath(@__DIR__, "plots", "neural_network_dashboard.png"))

println("\nSaved dashboards to plots/.")
