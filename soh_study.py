"""SoH estimation on the NASA battery ageing data (B0005 and B0018), tested cell-to-cell.
SoH = discharge capacity of a cycle / capacity of the cell's first discharge.
Features come from each discharge curve (voltage, temperature, time), NOT from the capacity value.
Usage: python soh_study.py <folder with B0005.mat and B0018.mat>   (needs scipy, scikit-learn, matplotlib)
"""
import sys, json, os, numpy as np, pandas as pd, scipy.io as sio
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
def t_to(v, t, thr):                      # first time the voltage falls to thr (else end of discharge)
    i = np.where(v <= thr)[0]; return t[i[0]] if len(i) else t[-1]
def cell(name):
    b = sio.loadmat(f"{ROOT}/{name}.mat", squeeze_me=True, struct_as_record=False)[name]
    rows = []
    for c in (c for c in b.cycle if c.type == "discharge"):
        d = c.data; v, t, T = np.atleast_1d(d.Voltage_measured), np.atleast_1d(d.Time), np.atleast_1d(d.Temperature_measured)
        rows.append(dict(cap=float(np.atleast_1d(d.Capacity)[0]), t_end=t[-1], t38=t_to(v, t, 3.8), t36=t_to(v, t, 3.6),
                         t34=t_to(v, t, 3.4), t32=t_to(v, t, 3.2), v_mean=v.mean(), T_mean=T.mean(), T_max=T.max(), T_rise=T.max() - T[0]))
    df = pd.DataFrame(rows); df["cycle"] = np.arange(1, len(df) + 1); df["SoH"] = df.cap / df.cap.iloc[0]
    for c in ["t_end", "t38", "t36", "t34", "t32", "v_mean", "T_mean", "T_max"]:   # relative to the cell's own first (fresh) cycle
        df[c + "_r"] = df[c] / df[c].iloc[0]
    return df
cells = {n: cell(n) for n in ("B0005", "B0018")}
FEATS = {"cycle number only": ["cycle"],
         "discharge-curve features": ["t_end", "t38", "t36", "t34", "t32", "v_mean", "T_mean", "T_max", "T_rise"],
         "relative discharge-curve features": ["t_end_r", "t38_r", "t36_r", "t34_r", "t32_r", "v_mean_r", "T_mean_r", "T_max_r", "T_rise"]}
MODELS = {"Ridge (linear baseline)": lambda: Ridge(alpha=1.0),
          "DNN (ReLU)": lambda: TransformedTargetRegressor(MLPRegressor(hidden_layer_sizes=(16, 8), max_iter=3000, learning_rate_init=0.01, random_state=42), transformer=StandardScaler()),
          "DNN (tanh, L2)": lambda: TransformedTargetRegressor(MLPRegressor(hidden_layer_sizes=(16, 8), activation="tanh", alpha=0.1, max_iter=5000, random_state=42), transformer=StandardScaler()),
          "Gradient boosting": lambda: GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=.05, random_state=42)}
res, curves = {}, {}
for tr, te in (("B0005", "B0018"), ("B0018", "B0005")):
    for fn, cols in FEATS.items():
        sc = StandardScaler().fit(cells[tr][cols]); Xtr, Xte = sc.transform(cells[tr][cols]), sc.transform(cells[te][cols])
        for mn, mk in MODELS.items():
            p = np.clip(mk().fit(Xtr, cells[tr].SoH).predict(Xte), 0, 1.05); y = cells[te].SoH.values
            k = f"train {tr} -> test {te} | {fn} | {mn}"
            res[k] = dict(MAE=mean_absolute_error(y, p), RMSE=mean_squared_error(y, p) ** .5, R2=r2_score(y, p)); curves[k] = p
            print(f"{tr}->{te} {fn:33s} {mn:24s} MAE {res[k]['MAE']:.4f} RMSE {res[k]['RMSE']:.4f} R2 {res[k]['R2']:.3f}")
json.dump(res, open("results_soh.json", "w"), indent=1)
os.makedirs("pics", exist_ok=True)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, (tr, te) in zip(ax, (("B0005", "B0018"), ("B0018", "B0005"))):
    a.plot(cells[te].cycle, cells[te].SoH, "k", lw=2, label="Actual")
    for mn, c in (("DNN (ReLU)", "tab:green"), ("Gradient boosting", "tab:blue")):
        a.plot(cells[te].cycle, curves[f"train {tr} -> test {te} | discharge-curve features | {mn}"], c, alpha=.85, label=mn)
    a.set(xlabel="Discharge cycle", ylabel="SoH", title=f"Train {tr}, test {te} (unseen cell)"); a.legend()
plt.tight_layout(); plt.savefig("pics/soh_pred.png", dpi=130)
