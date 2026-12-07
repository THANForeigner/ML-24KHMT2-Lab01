"""Kiem dinh F long nhau tren train (n = 35,000) cho cac nhom term cua mo hinh 54 term.
Chay tu goc repo: python scripts/nested_ftests.py .  (can statsmodels; in JSON ra stdout).
Ket qua duoc dua vao muc 4.3 cua report.md.
"""
import sys, json, numpy as np, pandas as pd, statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
root = sys.argv[1]
df = pd.read_csv(f"{root}/data/raw/ai_student_impact_dataset (1).csv")
sp = pd.read_csv(f"{root}/data/assignments.csv")
df = df.merge(sp, on="Student_ID"); tr = df[df.split=="train"].copy()
assert len(tr)==35000
tr = tr.rename(columns={"Post_Semester_GPA":"y","Pre_Semester_GPA":"P","Weekly_GenAI_Hours":"H","Traditional_Study_Hours":"S",
  "Primary_Use_Case":"U","Prompt_Engineering_Skill":"K","Major_Category":"M","Year_of_Study":"Y","Tool_Diversity":"T",
  "Paid_Subscription":"Pay","Institutional_Policy":"Pol","Perceived_AI_Dependency":"Dep","Anxiety_Level_During_Exams":"Anx"})
for c in ["H","P","S"]: tr[c+"c"] = tr[c]-tr[c].mean()
tr["Pay"]=tr["Pay"].astype(str)
base = "Pc + Sc + Hc + T + C(Pay) + C(M) + C(Y) + C(U) + C(K) + C(Pol) + C(Dep) + C(Anx)"
def fit(f): return smf.ols("y ~ "+f, tr).fit()
def F(small, big, label):
    a = anova_lm(small, big); r = a.iloc[1]
    pr2 = (small.ssr-big.ssr)/small.ssr
    rmse_s, rmse_b = np.sqrt(small.ssr/len(tr)), np.sqrt(big.ssr/len(tr))
    return dict(test=label, df=int(r.df_diff), F=round(float(r.F),2), p=float(r.get("Pr(>F)")), partial_R2=round(pr2,5),
                train_rmse_small=round(rmse_s,5), train_rmse_big=round(rmse_b,5))
out=[]
I0=fit(base); I1=fit(base+" + Hc:C(K)"); I2=fit(base+" + Hc:C(K) + Hc:C(U)"); I3=fit(base+" + Hc:C(K) + Hc:C(U) + C(U):C(K)")
I4=fit(base+" + Hc:C(K) + Hc:C(U) + C(U):C(K) + Hc:Pc + Hc:Sc")
out += [F(I0,I1,"seq: +H×K (I0→I1)"),F(I1,I2,"seq: +H×U (I1→I2)"),F(I2,I3,"seq: +U×K (I2→I3)"),F(I3,I4,"seq: +H×P,H×S (I3→I4)")]
full = base+" + I(Hc**2) + Hc:C(K) + Hc:C(U) + C(U):C(K)"   # = EN3/Ridge 54-term set
Full=fit(full)
for lab,drop in [("drop H² from full", " + I(Hc**2)"),("drop H×K from full"," + Hc:C(K)"),("drop H×U from full"," + Hc:C(U)"),("drop U×K from full"," + C(U):C(K)")]:
    out.append(F(fit(full.replace(drop,"")),Full,lab))
for lab,drop in [("drop Anxiety (9 dummy)"," + C(Anx)"),("drop Dependency (9 dummy)"," + C(Dep)"),("drop nhóm D"," + C(Dep) + C(Anx)"),
                 ("drop Tool_Diversity"," + T"),("drop Paid"," + C(Pay)"),("drop Policy"," + C(Pol)"),("drop Major"," + C(M)")]:
    out.append(F(fit(full.replace(drop,"")),Full,lab))
# equal-spacing test: score (1 col) nested in one-hot (k-1 cols)
tr["Ycode"]=tr["Y"].map({"Freshman":1,"Sophomore":2,"Junior":3,"Senior":4,"Graduate":5})
tr["Kcode"]=tr["K"].map({"Beginner":1,"Intermediate":2,"Advanced":3})
for lab,cat,score in [("Dependency: score vs one-hot","C(Dep)","Dep"),("Anxiety: score vs one-hot","C(Anx)","Anx"),
                      ("Year: score vs one-hot","C(Y)","Ycode")]:
    out.append(F(fit(full.replace(cat,score)),Full,"equal-spacing "+lab))
print(json.dumps(out,ensure_ascii=False,indent=1))
print("n_params full:",len(Full.params)-1, "  I3:",len(I3.params)-1)
