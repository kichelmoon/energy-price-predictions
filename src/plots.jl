# Plot helpers with a shared theme (Plots.jl, GR backend).

using Plots, Dates, Statistics

# Steel blue, terracotta, pine, ochre, slate purple, sand, ink
const PAL = (blue = "#3B5998", red = "#D96B43", green = "#2E6B56",
             ochre = "#E5A93C", purple = "#6C5B7B", sand = "#A89F91", ink = "#2B2B2B")

function set_theme!()
    default(fontfamily = "Helvetica", label = "", framestyle = :box, grid = true,
            gridalpha = 0.15, gridlinewidth = 0.5, titlefontsize = 11, guidefontsize = 9,
            tickfontsize = 8, legendfontsize = 8, foreground_color_legend = nothing,
            background_color_legend = RGBA(1, 1, 1, 0.8), dpi = 150)
end

"""Last `days` days of the test set: actual, model and naive benchmark."""
function plot_predictions(ts, y, ŷ, ŷ_naive, model_name; days = 21)
    k = findall(>=(ts[end] - Day(days)), ts)
    p = plot(ts[k], ŷ_naive[k], lw = 1, color = PAL.sand, ls = :dot, label = "Naive (same hour yesterday)",
             title = "Test period, last $days days", ylabel = "EUR/MWh", legend = :topleft)
    plot!(p, ts[k], y[k], lw = 1.8, color = PAL.blue, label = "Actual")
    plot!(p, ts[k], ŷ[k], lw = 1.6, color = PAL.red, ls = :dash, label = model_name)
    return p
end

function plot_scatter(y, ŷ)
    lo, hi = extrema(vcat(y, ŷ))
    p = scatter(y, ŷ, ms = 2, msw = 0, alpha = 0.35, color = PAL.purple,
                title = "Actual vs. predicted (test)",
                xlabel = "Actual (EUR/MWh)", ylabel = "Predicted (EUR/MWh)")
    plot!(p, [lo, hi], [lo, hi], color = PAL.ink, lw = 1.2, ls = :dash, label = "45° line",
          legend = :topleft)
    return p
end

function plot_residual_histogram(res)
    p = histogram(res, bins = 60, color = PAL.green, alpha = 0.75, lw = 0,
                  yscale = :log10, ylims = (0.8, Inf),
                  title = "Residuals y − ŷ (log scale)",
                  xlabel = "EUR/MWh", ylabel = "Count")
    vline!(p, [0], color = PAL.ink, lw = 1.2, ls = :dash)
    vline!(p, [mean(res)], color = PAL.red, lw = 1.2, label = "mean = $(round(mean(res), digits = 1))",
           legend = :topright)
    return p
end

"""Ridge coefficients on the standardised scale, without intercept."""
function plot_top_features(names, β; top_n = 12)
    coefs = β[2:end]                                     # β[1] is the intercept
    idx   = sortperm(abs.(coefs), rev = true)[1:min(top_n, length(coefs))]
    vals  = coefs[idx]
    bar(1:length(idx), vals, orientation = :h, yticks = (1:length(idx), string.(names[idx])),
        yflip = true, color = [v > 0 ? PAL.red : PAL.blue for v in vals], lw = 0,
        xlims = (-1.15, 1.15) .* maximum(abs, vals), ylims = (0.4, length(idx) + 0.6),
        title = "Ridge coefficients (standardised)", xlabel = "β  (red: price ↑, blue: price ↓)",
        left_margin = 8Plots.mm)
end

function plot_loss_curves(train_hist, val_hist, best_epoch)
    p = plot(train_hist, lw = 2, color = PAL.purple, label = "train",
             title = "SGD loss (½·MSE, standardised)", xlabel = "Epoch")
    plot!(p, val_hist, lw = 2, color = PAL.ochre, label = "validation")
    vline!(p, [best_epoch], color = PAL.ink, ls = :dash, label = "early stop ($best_epoch)")
    return p
end

dashboard(panels...; title, size = (1300, 820)) =
    plot(panels..., layout = (2, 2), size = size, margin = 5Plots.mm,
         plot_title = title, plot_titlefontsize = 15)
