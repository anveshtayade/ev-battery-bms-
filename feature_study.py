"""Feature-engineering study: does averaging recent voltage/current reduce SoC error?
Uses the same data, labels and train/test split as train_export.py.
Usage: python feature_study.py <dataset folder>      (needs pandas, scikit-learn, matplotlib)
"""
import sys, os, re, glob, json, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
TEMPS = ["n20degC", "n10degC", "0degC", "10degC", "25degC", "40degC"]
TEST = {"LA92", "US06", "Mixed7", "Mixed8"}
def secs(s): h, m, x = s.split(":"); return int(h)*3600 + int(m)*60 + float(x)
def read(p):
    with open(p, errors="ignore") as f: hdr = next(n for n, l in enumerate(f) if l.startswith("Time Stamp,Step"))
    return pd.read_csv(p, skiprows=[*range(hdr), hdr+1], usecols=["Prog Time","Voltage","Current","Temperature","Capacity"])
parts = []
for T in TEMPS:
    ps, ends = [], []
    for p in sorted(glob.glob(f"{ROOT}/{T}/*.csv")):
        b = os.path.basename(p)
        if not re.search(r"UDDS|HWFET|LA92|US06|Mixed", b): continue
        d = read(p)
        if d.Voltage.iloc[0] < 4.1 or abs(d.Capacity.iloc[-1]) < 1: continue
        t = d["Prog Time"].map(secs).values
        d = d.assign(sec=np.floor(t - t[0]).astype(int)).drop_duplicates("sec").reset_index(drop=True)
        ends.append(abs(d.Capacity.iloc[-1])); d["cycle"] = re.sub(r"^\d+_", "", b[:-4]); ps.append(d)
    Q = np.median(ends) / 0.95
    for d in ps:
        d["SoC"] = np.clip(1 + d.Capacity / Q, 0, 1); d["I"] = -d.Current
        for w in (30, 60):   # trailing average of the last w seconds (past data only)
            d[f"V{w}"] = d.Voltage.rolling(w, min_periods=1).mean(); d[f"I{w}"] = d.I.rolling(w, min_periods=1).mean()
    parts += ps
df = pd.concat(parts, ignore_index=True).dropna(subset=["Voltage","I","Temperature","SoC","V60","I60"]).reset_index(drop=True)
test = df.cycle.isin(TEST).values
SETS = {"Baseline (V, I, T)": ["Voltage","I","Temperature"],
        "+ 30 s averages": ["Voltage","I","Temperature","V30","I30"],
        "+ 60 s averages": ["Voltage","I","Temperature","V60","I60"],
        "+ 30 s and 60 s": ["Voltage","I","Temperature","V30","I30","V60","I60"]}
res = {}
for name, cols in SETS.items():
    X, y = df[cols].values, df.SoC.values
    sc = StandardScaler().fit(X[~test])
    dnn = MLPRegressor(hidden_layer_sizes=(64, 32), batch_size=512, max_iter=30, early_stopping=True, n_iter_no_change=6, random_state=42).fit(sc.transform(X[~test]), y[~test])
    gb = HistGradientBoostingRegressor(max_iter=300, random_state=42).fit(X[~test], y[~test])
    for m, p in (("DNN", dnn.predict(sc.transform(X[test]))), ("GradBoost", gb.predict(X[test]))):
        p = np.clip(p, 0, 1)
        res[f"{name} | {m}"] = dict(MAE=mean_absolute_error(y[test], p), RMSE=mean_squared_error(y[test], p)**.5, R2=r2_score(y[test], p))
        print(f"{name:20s} {m:9s} MAE {res[f'{name} | {m}']['MAE']:.4f}  RMSE {res[f'{name} | {m}']['RMSE']:.4f}  R2 {res[f'{name} | {m}']['R2']:.4f}", flush=True)
json.dump(res, open("results_features.json", "w"), indent=1)
os.makedirs("pics", exist_ok=True)
fig, ax = plt.subplots(figsize=(8, 4.2)); x = np.arange(len(SETS)); w = .38
for k, m in enumerate(("DNN", "GradBoost")):
    v = [res[f"{n} | {m}"]["RMSE"] for n in SETS]; b = ax.bar(x + (k-.5)*w, v, w, label=m)
    ax.bar_label(b, fmt="%.3f", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(list(SETS), fontsize=8); ax.set_ylabel("RMSE (SoC fraction)")
ax.set_title("Effect of averaged V and I features on SoC error"); ax.legend(); plt.tight_layout(); plt.savefig("pics/feature_study.png", dpi=130)
