"""Chan doan phan du cua Ridge (alpha = 268.3) tren validation (n = 7,500).
Chay tu goc repo: python scripts/residual_diagnostics.py
Khong dung test. In bang ra stdout va luu hinh vao reports/figures/F60_ridge_residual_diagnostics.png.
Ket qua duoc dua vao muc 4.5 cua report.md.
"""
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, "src")
pipe = joblib.load("outputs/ridge/models/ridge_pipeline.joblib")
va = pd.read_csv("data/validation/dataset.csv")
feats = ["Pre_Semester_GPA", "Traditional_Study_Hours", "Weekly_GenAI_Hours", "Tool_Diversity", "Paid_Subscription",
         "Year_of_Study", "Major_Category", "Primary_Use_Case", "Prompt_Engineering_Skill", "Institutional_Policy",
         "Perceived_AI_Dependency", "Anxiety_Level_During_Exams"]
y = va["Post_Semester_GPA"].to_numpy()
raw = pipe.predict(va[feats])               # artifact da clip 4.0 trong model hoac khong; ta tu clip de chac chan
pred = np.clip(raw, 0, 4)
res = y - pred
va = va.assign(pred=pred, res=res, ceil=(y >= 4.0))
n = len(va)
rmse = lambda r: float(np.sqrt(np.mean(np.square(r))))
print(f"n={n}  RMSE={rmse(res):.5f}  mean residual={res.mean():+.5f}  SD={res.std():.5f}")
print(f"skew={stats.skew(res):.3f}  excess kurtosis={stats.kurtosis(res):.3f}")
print(f"|res| <= 0.1: {np.mean(np.abs(res)<=0.1):.1%}   <= 0.2: {np.mean(np.abs(res)<=0.2):.1%}   <= 0.3: {np.mean(np.abs(res)<=0.3):.1%}")

def tab(by, label):
    g = va.groupby(by, observed=True)["res"].agg(n="size", bias="mean", rmse=lambda r: rmse(r))
    g.index.name = label
    print(f"\n{label}\n{g.round(4).to_string()}")
    return g

va["pred_bin"] = pd.cut(va["pred"], [0, 2.5, 3.0, 3.5, 3.8, 3.99, 4.0001], right=False)
tab("pred_bin", "Theo GPA du doan")
tab("ceil", "Thuc te = 4.0 (tran)")
tab("Primary_Use_Case", "Theo Use Case")
tab("Prompt_Engineering_Skill", "Theo Prompt Skill")
va["hours_bin"] = pd.qcut(va["Weekly_GenAI_Hours"], 4)
tab("hours_bin", "Theo gio AI (tu phan vi)")

# Phuong sai khong doi: Breusch-Pagan don gian (res^2 theo pred), chi tren vung chua cham tran
m = va["pred"] < 3.99
sl = stats.linregress(va.loc[m, "pred"], va.loc[m, "res"] ** 2)
print(f"\nres^2 ~ pred (pred < 3.99, n={int(m.sum())}): slope={sl.slope:+.4f} p={sl.pvalue:.2g} R2={sl.rvalue**2:.4f}")
print(f"Phan tram dong pred >= 3.99 ma thuc te < 4.0: {np.mean(~va.loc[~m, 'ceil']):.1%} (n={int((~m).sum())})")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].scatter(va["pred"], va["res"], s=3, alpha=0.25, color="#4a3fb5")
ax[0].axhline(0, color="#a02020", lw=1)
ax[0].set(xlabel="GPA dự đoán", ylabel="phần dư = thực tế - dự đoán", title="Phần dư theo GPA dự đoán (validation)")
qs = stats.probplot(res, dist="norm")
ax[1].scatter(qs[0][0], qs[0][1], s=3, alpha=0.4, color="#4a3fb5")
ax[1].plot(qs[0][0], qs[1][1] + qs[1][0] * qs[0][0], color="#a02020", lw=1)
ax[1].set(xlabel="phân vị lý thuyết (chuẩn)", ylabel="phân vị phần dư", title="Q-Q plot của phần dư (validation)")
fig.tight_layout()
fig.savefig("reports/figures/F60_ridge_residual_diagnostics.png", dpi=150)
