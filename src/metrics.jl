# Point forecast metrics.

using Statistics, Printf

rmse(y, ŷ) = sqrt(mean(abs2, y .- ŷ))
mae(y, ŷ)  = mean(abs, y .- ŷ)
bias(y, ŷ) = mean(y .- ŷ)  # positive means under-prediction
r2(y, ŷ)   = 1 - sum(abs2, y .- ŷ) / sum(abs2, y .- mean(y))

metrics(y, ŷ) = (RMSE = rmse(y, ŷ), MAE = mae(y, ŷ), Bias = bias(y, ŷ), R2 = r2(y, ŷ))

function print_metrics_table(rows::Vector{<:Pair})
    println("\n| Model | RMSE | MAE | Bias | R² |")
    println("|---|---:|---:|---:|---:|")
    for (name, m) in rows
        @printf("| %s | %.2f | %.2f | %+.2f | %.3f |\n", name, m.RMSE, m.MAE, m.Bias, m.R2)
    end
end
