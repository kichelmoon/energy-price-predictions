# Forecasting models: ridge regression and a small neural network.

using LinearAlgebra, Statistics, Random

# Standardisation, fitted on the training set only
struct Scaler
    μ::Matrix{Float64}
    σ::Matrix{Float64}
end
function Scaler(X::AbstractMatrix)
    σ = std(X, dims = 1)
    σ[σ .== 0] .= 1.0
    return Scaler(mean(X, dims = 1), σ)
end
standardize(s::Scaler, X) = (X .- s.μ) ./ s.σ

struct TargetScaler
    μ::Float64
    σ::Float64
end
TargetScaler(y::AbstractVector) = TargetScaler(mean(y), std(y) == 0 ? 1.0 : std(y))
standardize(s::TargetScaler, y) = (y .- s.μ) ./ s.σ
destandardize(s::TargetScaler, z) = z .* s.σ .+ s.μ

# Ridge regression: β̂ = argmin ‖y − Xβ‖² + λ‖β₋₀‖²
# Solved via (XᵀX + λD)β = Xᵀy with D = diag(0, 1, …, 1)
with_intercept(X) = hcat(ones(size(X, 1)), X)

function fit_ridge(X::AbstractMatrix, y::AbstractVector, λ::Real)
    Xd = with_intercept(X)
    D  = Diagonal(vcat(0.0, ones(size(X, 2))))      # do not shrink the intercept
    return Symmetric(Xd' * Xd + λ * D) \ (Xd' * y)
end
predict_ridge(β, X) = with_intercept(X) * β

"""
    select_lambda(Xtr, ytr, Xval, yval; grid)

Picks λ with the lowest validation MSE on a log grid.
"""
function select_lambda(Xtr, ytr, Xval, yval; grid = 10.0 .^ range(-3, 4, length = 29))
    errs = [mean(abs2, yval .- predict_ridge(fit_ridge(Xtr, ytr, λ), Xval)) for λ in grid]
    return grid[argmin(errs)]
end

# Neural network: one hidden ReLU layer, per-sample SGD (after "Grokking Deep Learning")
relu(z)   = max.(0, z)
d_relu(z) = Float64.(z .> 0)

mutable struct MLP
    W1::Matrix{Float64}; b1::Matrix{Float64}
    W2::Matrix{Float64}; b2::Matrix{Float64}
end
function MLP(n_in::Int, n_hidden::Int; rng = Random.default_rng())
    MLP(randn(rng, n_in, n_hidden) .* sqrt(2 / n_in), zeros(1, n_hidden),   # He init
        randn(rng, n_hidden, 1) .* sqrt(1 / n_hidden), zeros(1, 1))
end
forward(m::MLP, X) = vec(relu(X * m.W1 .+ m.b1) * m.W2 .+ m.b2)

"""
    train_mlp(Xtr, ytr, Xval, yval; hidden, epochs, lr, seed)

SGD with early stopping, keeps the weights with the lowest validation loss.
Returns `(model, train_hist, val_hist, best_epoch)`.
"""
function train_mlp(Xtr, ytr, Xval, yval; hidden = 16, epochs = 60, lr = 0.005, seed = 42)
    rng = MersenneTwister(seed)
    m = MLP(size(Xtr, 2), hidden; rng)
    best, best_val, best_epoch = deepcopy(m), Inf, 0
    train_hist, val_hist = Float64[], Float64[]

    for epoch in 1:epochs
        total = 0.0
        for i in randperm(rng, size(Xtr, 1))
            x  = Xtr[i:i, :]
            z1 = x * m.W1 .+ m.b1
            a1 = relu(z1)
            ŷ  = (a1 * m.W2 .+ m.b2)[1]
            δ2 = ŷ - ytr[i]                       # ∂/∂ŷ of ½(ŷ − y)²
            total += 0.5 * δ2^2

            δ1 = (δ2 .* m.W2') .* d_relu(z1)
            m.W2 .-= lr .* (a1' .* δ2);  m.b2 .-= lr * δ2
            m.W1 .-= lr .* (x' * δ1);    m.b1 .-= lr .* δ1
        end
        push!(train_hist, total / size(Xtr, 1))
        push!(val_hist, 0.5 * mean(abs2, forward(m, Xval) .- yval))
        if val_hist[end] < best_val
            best, best_val, best_epoch = deepcopy(m), val_hist[end], epoch
        end
        (epoch == 1 || epoch % 10 == 0) &&
            println("  epoch $(lpad(epoch, 3))  train ½MSE = $(round(train_hist[end], digits = 4))" *
                    "   val ½MSE = $(round(val_hist[end], digits = 4))")
    end
    return best, train_hist, val_hist, best_epoch
end
