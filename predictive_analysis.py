"""
Predictive Analytics Using Historical Data
Forecasts future revenue trends by comparing a regression model, a tree-based
model, and a classical time-series model on the same historical dataset.

Pipeline:
1. Generate/clean a historical daily revenue dataset (swap in your own CSV easily)
2. Feature engineering: calendar features + lag/rolling features for the ML models
3. Time-based train/test split (no shuffling — this is a time series)
4. Train three models: Linear Regression, Random Forest, Holt-Winters (statsmodels)
5. Evaluate with MAE, RMSE, MAPE, R²
6. Forecast the next 30 days with the best model
7. Export predictions, forecast, metrics, and chart PNGs
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.holtwinters import ExponentialSmoothing

np.random.seed(7)
sns.set_style("whitegrid")
OUT_DIR = "/home/claude/outputs2"
os.makedirs(OUT_DIR, exist_ok=True)

COL_C0, COL_C1, COL_C2, COL_C3 = "#2F6F5E", "#C98A2C", "#B4544A", "#4A6FA5"

# ---------------------------------------------------------------
# 1. HISTORICAL DATA
#    (Replace with `pd.read_csv("your_data.csv", parse_dates=["date"])`
#     to use real data — keep a "date" and "revenue" column.)
# ---------------------------------------------------------------
N_DAYS = 3 * 365
dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=N_DAYS, freq="D")

t = np.arange(N_DAYS)
trend = 800 + t * 0.9                                        # slow upward trend
yearly_season = 220 * np.sin(2*np.pi*t/365.25 + 1.2)          # yearly seasonality
weekly_season = 90 * np.sin(2*np.pi*t/7 + 0.4)                # weekly seasonality (weekend lift)
noise = np.random.normal(0, 55, N_DAYS)
revenue = trend + yearly_season + weekly_season + noise

# a few promo spikes and one dip (e.g. site outage) to make it realistic
promo_days = np.random.choice(N_DAYS, size=10, replace=False)
revenue[promo_days] += np.random.uniform(300, 600, size=10)
dip_start = N_DAYS - 200
revenue[dip_start:dip_start+3] *= 0.4

df = pd.DataFrame({"date": dates, "revenue": np.clip(revenue, 50, None).round(2)})

# simulate a few missing values, like a real export would have
missing_idx = np.random.choice(df.index[30:], size=8, replace=False)
df.loc[missing_idx, "revenue"] = np.nan

# ---------------------------------------------------------------
# 2. CLEANING & PREPROCESSING
# ---------------------------------------------------------------
n_missing_before = df["revenue"].isna().sum()
df["revenue"] = df["revenue"].interpolate(method="linear").bfill()
print(f"Filled {n_missing_before} missing values via linear interpolation.")

df["dow"] = df["date"].dt.dayofweek
df["month"] = df["date"].dt.month
df["day_of_year"] = df["date"].dt.dayofyear
df["is_weekend"] = (df["dow"] >= 5).astype(int)
df["time_idx"] = np.arange(len(df))

for lag in [1, 7, 14, 30]:
    df[f"lag_{lag}"] = df["revenue"].shift(lag)
for win in [7, 30]:
    df[f"roll_mean_{win}"] = df["revenue"].shift(1).rolling(win).mean()
    df[f"roll_std_{win}"] = df["revenue"].shift(1).rolling(win).std()

df_model = df.dropna().reset_index(drop=True)

feature_cols = ["time_idx","dow","month","day_of_year","is_weekend",
                 "lag_1","lag_7","lag_14","lag_30","roll_mean_7","roll_mean_30","roll_std_7","roll_std_30"]

# ---------------------------------------------------------------
# 3. TIME-BASED TRAIN/TEST SPLIT
# ---------------------------------------------------------------
TEST_DAYS = 60
train = df_model.iloc[:-TEST_DAYS].copy()
test = df_model.iloc[-TEST_DAYS:].copy()

X_train, y_train = train[feature_cols], train["revenue"]
X_test, y_test = test[feature_cols], test["revenue"]

# ---------------------------------------------------------------
# 4. MODELS
# ---------------------------------------------------------------
results = {}

lin = LinearRegression().fit(X_train, y_train)
pred_lin = lin.predict(X_test)
results["Linear Regression"] = pred_lin

rf = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=7).fit(X_train, y_train)
pred_rf = rf.predict(X_test)
results["Random Forest"] = pred_rf

# Holt-Winters uses only the raw series (train portion), forecasts len(test) steps ahead
hw_train_series = df.set_index("date")["revenue"].iloc[:-TEST_DAYS]
hw_model = ExponentialSmoothing(hw_train_series, trend="add", seasonal="add", seasonal_periods=7).fit()
pred_hw = hw_model.forecast(TEST_DAYS).values
results["Holt-Winters (Time Series)"] = pred_hw

# ---------------------------------------------------------------
# 5. EVALUATION
# ---------------------------------------------------------------
def mape(y_true, y_pred):
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)

metrics = {}
for name, pred in results.items():
    metrics[name] = {
        "MAE": round(mean_absolute_error(y_test, pred), 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_test, pred))), 2),
        "MAPE": round(mape(y_test.values, pred), 2),
        "R2": round(r2_score(y_test, pred), 3),
    }
    print(name, metrics[name])

best_model_name = min(metrics, key=lambda k: metrics[k]["RMSE"])
print(f"\nBest model by RMSE: {best_model_name}")

# ---------------------------------------------------------------
# 6. FUTURE FORECAST (next 30 days) using the best-performing model family
# ---------------------------------------------------------------
FUTURE_DAYS = 30

if best_model_name == "Holt-Winters (Time Series)":
    full_series = df.set_index("date")["revenue"]
    final_hw = ExponentialSmoothing(full_series, trend="add", seasonal="add", seasonal_periods=7).fit()
    future_forecast = final_hw.forecast(FUTURE_DAYS)
    future_dates = future_forecast.index
    future_values = future_forecast.values
    resid_std = float(np.std(full_series[-90:] - final_hw.fittedvalues[-90:]))
else:
    best_model = rf if best_model_name == "Random Forest" else lin
    # refit on ALL available data for the production forecast
    best_model.fit(df_model[feature_cols], df_model["revenue"])
    history = df.copy()
    future_rows = []
    future_dates = pd.date_range(start=df["date"].iloc[-1] + pd.Timedelta(days=1), periods=FUTURE_DAYS, freq="D")
    for fd in future_dates:
        tmp = pd.concat([history, pd.DataFrame({"date":[fd], "revenue":[np.nan]})], ignore_index=True)
        tmp["dow"] = tmp["date"].dt.dayofweek
        tmp["month"] = tmp["date"].dt.month
        tmp["day_of_year"] = tmp["date"].dt.dayofyear
        tmp["is_weekend"] = (tmp["dow"]>=5).astype(int)
        tmp["time_idx"] = np.arange(len(tmp))
        for lag in [1,7,14,30]:
            tmp[f"lag_{lag}"] = tmp["revenue"].shift(lag)
        for win in [7,30]:
            tmp[f"roll_mean_{win}"] = tmp["revenue"].shift(1).rolling(win).mean()
            tmp[f"roll_std_{win}"] = tmp["revenue"].shift(1).rolling(win).std()
        row = tmp.iloc[[-1]][feature_cols]
        pred_val = float(best_model.predict(row)[0])
        history = pd.concat([history, pd.DataFrame({"date":[fd], "revenue":[pred_val]})], ignore_index=True)
        future_rows.append(pred_val)
    future_values = np.array(future_rows)
    resid_std = float(np.std(y_test.values - results[best_model_name]))

# ---------------------------------------------------------------
# 7. VISUALIZATIONS
# ---------------------------------------------------------------
plt.figure(figsize=(11,4.2))
plt.plot(df["date"], df["revenue"], color="#9AA3AE", linewidth=0.9, label="Historical (cleaned)")
plt.plot(test["date"], y_test, color=COL_C3, linewidth=1.8, label="Actual (test period)")
plt.plot(test["date"], results[best_model_name], color=COL_C1, linewidth=1.8, linestyle="--", label=f"Predicted ({best_model_name})")
plt.title("Historical Revenue with Hold-Out Test Predictions")
plt.legend(); plt.tight_layout()
plt.savefig(f"{OUT_DIR}/01_history_and_test.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(7,4.2))
bar_metrics = ["MAE","RMSE","MAPE"]
x = np.arange(len(bar_metrics)); width = 0.25
for i,(name) in enumerate(metrics.keys()):
    vals = [metrics[name][m] for m in bar_metrics]
    ax.bar(x + i*width, vals, width, label=name, color=[COL_C0,COL_C1,COL_C2][i])
ax.set_xticks(x+width); ax.set_xticklabels(bar_metrics)
ax.set_title("Model Comparison (lower is better)")
ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/02_model_comparison.png", dpi=150); plt.close()

resid = y_test.values - results[best_model_name]
plt.figure(figsize=(7,4))
sns.histplot(resid, kde=True, color=COL_C3)
plt.axvline(0, color="#20242E", linestyle="--", linewidth=1)
plt.title(f"Residual Distribution — {best_model_name}")
plt.xlabel("Actual − Predicted")
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/03_residuals.png", dpi=150); plt.close()

plt.figure(figsize=(11,4.2))
recent = df[df["date"] >= df["date"].max() - pd.Timedelta(days=120)]
plt.plot(recent["date"], recent["revenue"], color=COL_C3, label="Recent actual")
plt.plot(future_dates, future_values, color=COL_C1, linestyle="--", label="30-day forecast")
plt.fill_between(future_dates, future_values-1.96*resid_std, future_values+1.96*resid_std, color=COL_C1, alpha=0.15, label="~95% interval")
plt.title(f"30-Day Forecast — {best_model_name}")
plt.legend(); plt.tight_layout()
plt.savefig(f"{OUT_DIR}/04_future_forecast.png", dpi=150); plt.close()

# ---------------------------------------------------------------
# 8. EXPORTS
# ---------------------------------------------------------------
history_export = df[["date","revenue"]].copy()
history_export["date"] = history_export["date"].dt.strftime("%Y-%m-%d")
history_export.to_csv(f"{OUT_DIR}/historical_data_clean.csv", index=False)

test_export = pd.DataFrame({
    "date": test["date"].dt.strftime("%Y-%m-%d"),
    "actual": y_test.values,
    **{f"pred_{n.split(' ')[0].lower()}": v for n,v in results.items()}
})
test_export.to_csv(f"{OUT_DIR}/test_predictions.csv", index=False)

forecast_export = pd.DataFrame({
    "date": pd.to_datetime(future_dates).strftime("%Y-%m-%d"),
    "forecast": np.round(future_values,2),
    "lower_95": np.round(future_values-1.96*resid_std,2),
    "upper_95": np.round(future_values+1.96*resid_std,2),
})
forecast_export.to_csv(f"{OUT_DIR}/future_forecast.csv", index=False)

summary = {
    "n_days_history": len(df),
    "n_missing_filled": int(n_missing_before),
    "test_days": TEST_DAYS,
    "future_days": FUTURE_DAYS,
    "best_model": best_model_name,
    "metrics": metrics,
    "history": [{"date": d.strftime("%Y-%m-%d"), "revenue": round(float(r),2)} for d,r in zip(df["date"], df["revenue"])],
    "test": [{"date": d, "actual": round(float(a),2), "predicted": round(float(p),2)}
             for d,a,p in zip(test_export["date"], y_test.values, results[best_model_name])],
    "forecast": forecast_export.to_dict(orient="records"),
}
with open(f"{OUT_DIR}/forecast_summary.json","w") as f:
    json.dump(summary, f, indent=2)

print("\nDone. Files written to", OUT_DIR)
print(os.listdir(OUT_DIR))
