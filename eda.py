from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from lifelines import KaplanMeierFitter

from param import H, LANDMARK_PATH, load_raw, window_flags

Path("eda_out").mkdir(exist_ok=True)
lm = pd.read_pickle(LANDMARK_PATH)
w, flags, n_meas = window_flags(load_raw(), lm.index)

print("доля пациентов хотя бы с одним измерением в окне:")
print((n_meas > 0).mean().round(3).to_string())
print("\nдоля пациентов, у которых признак встречался:")
print(flags.groupby(w["patient_id"]).any().mean().round(3).to_string())
print("\nдоля часов с признаком:")
print(flags.mean().round(3).to_string())

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
KaplanMeierFitter().fit(lm["time"], lm["event_T"], label="все").plot_cumulative_density(ax=ax[0])
ax[0].set_title("Накопленная вероятность смерти")
ax[0].set_xlabel("Дни после 48 ч")
for s in flags.columns:
    first = w.loc[flags[s]].groupby("patient_id")["ICULOS"].min().reindex(lm.index)
    KaplanMeierFitter().fit(first.fillna(H), first.notna(), label=s).plot_cumulative_density(ax=ax[1], ci_show=False)
ax[1].set_title("Время до первого отклонения")
ax[1].set_xlabel("Часы с поступления в ICU")
fig.tight_layout()
fig.savefig("eda_out/eda.png", dpi=130)
