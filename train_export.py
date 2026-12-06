"""Train SoC estimators on the LG 18650HG2 dataset (McMaster University) and export for the website.

Usage:  python train_export.py <folder containing 0degC, 10degC, 25degC, 40degC, n10degC, n20degC>
Needs:  pip install pandas scikit-learn matplotlib

How SoC is obtained (the dataset has no SoC column):
  * Every drive-cycle file starts from a fully charged cell (~4.2 V) with the cycler's Ah counter at 0.
  * Cycles run until 95% of the 1C capacity is discharged, so  Q = |final Ah| / 0.95  for each temperature.
  * SoC = 1 - (Ah discharged so far) / Q      (1.0 = full, 0.0 = empty)
Inputs to the model: terminal voltage (V), current (A, discharge positive), temperature (C).
"""
import sys, os, re, glob, json, time
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, explained_variance_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
TEMPS = ["n20degC", "n10degC", "0degC", "10degC", "25degC", "40degC"]
TEST_CYCLES = {"LA92", "US06", "Mixed7", "Mixed8"}      # never seen during training
os.makedirs("pics", exist_ok=True)

def secs(s):
    h, m, x = s.split(":"); return int(h) * 3600 + int(m) * 60 + float(x)

def read(path):
    with open(path, errors="ignore") as f:
        hdr = next(n for n, l in enumerate(f) if l.startswith("Time Stamp,Step"))
    return pd.read_csv(path, skiprows=[*range(hdr), hdr + 1],
                       usecols=["Prog Time", "Voltage", "Current", "Temperature", "Capacity"])

frames = []
for T in TEMPS:
    parts, ends = [], []
    for p in sorted(glob.glob(f"{ROOT}/{T}/*.csv")):
        b = os.path.basename(p)
        if not re.search(r"UDDS|HWFET|LA92|US06|Mixed", b): continue
        d = read(p)
        if d.Voltage.iloc[0] < 4.1 or abs(d.Capacity.iloc[-1]) < 1: continue   # skip truncated / not-full-start files
        t = d["Prog Time"].map(secs).values
        d = d.assign(sec=np.floor(t - t[0]).astype(int)).drop_duplicates("sec")  # resample to 1 s
        ends.append(abs(d.Capacity.iloc[-1]))
        d["cycle"] = re.sub(r"^\d+_", "", b[:-4]); d["setT"] = T
        parts.append(d)
    Q = np.median(ends) / 0.95
    for d in parts:
        d["SoC"] = np.clip(1 + d.Capacity / Q, 0, 1)
        d["I"] = -d.Current                                   # discharge positive
    print(f"{T:8s} capacity Q = {Q:.3f} Ah, files used = {len(parts)}")
    frames += parts

df = pd.concat(frames, ignore_index=True)
df = df.dropna(subset=["Voltage", "I", "Temperature", "SoC"]).reset_index(drop=True)   # drop sensor gaps
df["test"] = df.cycle.isin(TEST_CYCLES)
X = df[["Voltage", "I", "Temperature"]].values; y = df.SoC.values
Xtr, ytr, Xte, yte = X[~df.test], y[~df.test], X[df.test], y[df.test]
print(f"train rows {len(Xtr)}, test rows {len(Xte)} (test cycles: {sorted(TEST_CYCLES)})")

sc = StandardScaler().fit(Xtr)
dnn = MLPRegressor(hidden_layer_sizes=(64, 32), batch_size=512, max_iter=40, early_stopping=True,
                   n_iter_no_change=6, random_state=42).fit(sc.transform(Xtr), ytr)
gb = HistGradientBoostingRegressor(max_iter=300, random_state=42).fit(Xtr, ytr)
preds = {"DNN": np.clip(dnn.predict(sc.transform(Xte)), 0, 1), "XGBoost-style (HistGB)": np.clip(gb.predict(Xte), 0, 1)}

results = {}
for k, p in preds.items():
    results[k] = dict(MAE=mean_absolute_error(yte, p), MSE=mean_squared_error(yte, p),
                      RMSE=mean_squared_error(yte, p) ** .5, R2=r2_score(yte, p), ExplainedVar=explained_variance_score(yte, p))
    print(k, {m: round(v, 4) for m, v in results[k].items()})
json.dump(results, open("results.json", "w"), indent=1)

json.dump({"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
           "W": [w.tolist() for w in dnn.coefs_], "b": [b.tolist() for b in dnn.intercepts_]}, open("model.json", "w"))

# plots
p = preds["DNN"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
idx = np.random.RandomState(0).choice(len(yte), min(20000, len(yte)), replace=False)
ax[0].scatter(yte[idx], p[idx], s=2, alpha=.3); ax[0].plot([0, 1], [0, 1], "r--")
ax[0].set(xlabel="Actual SoC", ylabel="Predicted SoC", title="DNN: predicted vs actual (unseen cycles)")
sel = df[df.test & (df.cycle == "US06") & (df.setT == "25degC")]
if len(sel):
    m = (df.test & (df.cycle == "US06") & (df.setT == "25degC")).values
    pm = p[np.cumsum(df.test.values)[m] - 1]
    ax[1].plot(sel.SoC.values, label="Actual"); ax[1].plot(pm, label="DNN", alpha=.8)
    ax[1].set(xlabel="Time (s)", ylabel="SoC", title="US06 cycle at 25 °C"); ax[1].legend()
plt.tight_layout(); plt.savefig("pics/soc_pred_vs_actual.png", dpi=130)
print("saved model.json, results.json, pics/soc_pred_vs_actual.png")
