# Data loading, features and chronological splits.
using CSV, DataFrames, Dates

const DATA_PATH   = joinpath(@__DIR__, "..", "data", "entsoe_hourly_data_de_lu.csv")
const LABEL_COL   = :energy_prices

# Chronological split, no shuffling to avoid look ahead bias.
const VAL_START  = DateTime(2025, 7, 1)
const TEST_START = DateTime(2026, 1, 1)

"""
    load_hourly(path) -> DataFrame

Reads the prepared ENTSO-E CSV and keeps local wall clock time.
"""
function load_hourly(path::AbstractString = DATA_PATH)
    isfile(path) || error("""
        $path not found.
        Run data/data.ipynb (ENTSO-E API key needed) or data/create_dummy_csv.py first.""")
    df = CSV.read(path, DataFrame)
    rename!(df, 1 => :timestamp)
    df.timestamp = DateTime.(first.(string.(df.timestamp), 19), dateformat"yyyy-mm-dd HH:MM:SS")
    sort!(df, :timestamp)
    return df
end

"""
    add_price_lags!(df; lags = (24, 168))

Adds lagged prices as features. Day D clears at noon the day before,
so lags of 24h or more are known at forecast time. Incomplete rows are dropped.
"""
function add_price_lags!(df::DataFrame; lags = (24, 168))
    y = df[!, LABEL_COL]
    for L in lags
        col = Vector{Union{Missing,Float64}}(missing, nrow(df))
        col[L+1:end] .= y[1:end-L]
        df[!, Symbol("price_lag_$(L)h")] = col
    end
    dropmissing!(df)
    return df
end

"""
    split_indices(timestamps) -> (train, val, test)

Index vectors for a chronological train, validation and test split.
"""
function split_indices(ts::AbstractVector{DateTime})
    train = findall(<(VAL_START), ts)
    val   = findall(t -> VAL_START <= t < TEST_START, ts)
    test  = findall(>=(TEST_START), ts)
    return train, val, test
end
