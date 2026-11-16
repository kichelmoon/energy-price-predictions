"""Synthetic stand-in for the ENTSO-E dataset with the same columns and time span.

Runs the Julia pipeline without an API key. The numbers are made up, so do not interpret results.
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
idx = pd.date_range("2023-01-01 00:00", "2026-06-30 23:00", freq="1h", tz="Europe/Berlin")
n = len(idx)
hour = idx.hour.to_numpy()
doy = idx.dayofyear.to_numpy()
weekend = np.asarray(idx.dayofweek >= 5)

# Solar: daily bell shape, stronger in summer
summer = 0.55 + 0.45 * np.cos(2 * np.pi * (doy - 172) / 365.25)
solar = np.clip(np.maximum(0, np.sin((hour - 6) * np.pi / 14)) * 45000 * summer
                + rng.normal(0, 1500, n), 0, None)

# Wind: slowly varying AR(1) process, stronger in winter
w = np.zeros(n)
for t in range(1, n):
    w[t] = 0.985 * w[t - 1] + rng.normal(0, 1.0)
winter = 1.0 + 0.4 * np.cos(2 * np.pi * (doy - 15) / 365.25)
wind = np.clip(18000 * winter + 2200 * w, 1000, 60000)

# Load forecast: daily, weekly and annual pattern
load = (52000 + 10000 * np.sin((hour - 6) * np.pi / 12) ** 2
        - 7000 * weekend + 4000 * np.cos(2 * np.pi * (doy - 15) / 365.25)
        + rng.normal(0, 1200, n))

# Price: residual load merit order plus AR(1) noise and rare spikes
residual_load = load - solar - wind
noise = np.zeros(n)
for t in range(1, n):
    noise[t] = 0.9 * noise[t - 1] + rng.normal(0, 6)
spikes = rng.binomial(1, 0.003, n) * rng.normal(150, 120, n)
price = 85 + 0.0035 * (residual_load - 25000) + noise + spikes

df = pd.DataFrame({"energy_prices": price.round(2),
                   "load_forecast": load.round(1),
                   "day_ahead_solar_forecast": solar.round(1),
                   "wind_forecast": wind.round(1)}, index=idx)

# Cyclical calendar features
df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
days_in_year = np.where(idx.is_leap_year, 366, 365)
df["day_of_year_sin"] = np.sin(2 * np.pi * doy / days_in_year)
df["day_of_year_cos"] = np.cos(2 * np.pi * doy / days_in_year)

# One-hot weekday and month
wd = pd.get_dummies(idx.dayofweek, prefix="weekday", dtype=int).set_index(idx)
mo = pd.get_dummies(idx.month, prefix="month", dtype=int).set_index(idx)
df = pd.concat([df, wd, mo], axis=1)

out = Path(__file__).resolve().parent / "entsoe_hourly_data_de_lu.csv"
df.to_csv(out)
print(f"Wrote {len(df)} rows × {df.shape[1]} columns to {out}")
