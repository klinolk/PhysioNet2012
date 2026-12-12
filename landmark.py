"""
история H часов, горизонт T дней после окна, разбиение 70/30
исключаем умерших или выписанных до конца окна и пациентов с почти пустой историей
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from param import H, LANDMARK_PATH, MIN_ROWS, OUTCOME, PAT_PATH, T, VIT, load_raw

raw = load_raw()
pat = pd.read_pickle(PAT_PATH)
start = H / 24                                   # конец окна в днях

surv = pat["Survival"].where(pat["Survival"] >= 0)          # -1 - смерть не зарегистрирована
los = pat["Length_of_stay"].where(pat["Length_of_stay"] >= 0)
if OUTCOME == "death30":
    death = surv.notna()
    day = surv.fillna(np.inf)
    ok = day >= start
else:
    death = pat["In-hospital_death"] == 1
    day = surv.where(death, los)
    ok = day.notna() & (day >= start)

print("всего: %d\nумерли/выписаны до конца окна или нет длительности: %d" % (len(pat), (~ok).sum()))
lm = pat[ok].copy()
rows = raw[raw[VIT].notna().any(axis=1)].groupby("patient_id").size()
lm["obs_rows"] = rows.reindex(lm.index).fillna(0).astype(int)
few = lm["obs_rows"] < MIN_ROWS
print("исключаем с короткой историей: %d" % few.sum())
lm = lm[~few].copy()

# дни заданы целыми, смерть в день окончания окна считаем через полдня
t = (day.reindex(lm.index) - start).clip(lower=0.5)
lm["time"] = t.clip(upper=T)
lm["event_T"] = (death.reindex(lm.index) & (t < T)).astype(int)

strata = lm["event_T"].astype(str) + "_" + lm["set"] + "_" + lm["ICUType"].fillna(0).astype(int).astype(str)
_, test_ids = train_test_split(lm.index, test_size=0.3, stratify=strata, random_state=0)
lm["split"] = "train"
lm.loc[test_ids, "split"] = "test"

print(lm.groupby("split").agg(n=("event_T", "size"), events=("event_T", "sum"), mean_time=("time", "mean")))
lm.to_pickle(LANDMARK_PATH)
