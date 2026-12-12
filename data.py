"""
читает set-a/b/c (по файлу *.txt на пациента: Time,Parameter,Value) и Outcomes-*.txt
и строит почасовую таблицу того же вида, что в эксперименте 2019
"""
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from param import H, PAT_PATH, RAW_PATH, VIT

STATIC = ["Age", "Gender", "Height", "ICUType", "Weight"]
# имя в 2012 -> имя в пайплайне. MAP берётся из инвазивного и неинвазивного, SpO2 в данных нет, есть SaO2
RENAME = {"HR": "HR", "RespRate": "Resp", "Temp": "Temp", "MAP": "MAP", "NIMAP": "MAP", "SaO2": "O2Sat"}
# грубые артефакты записи отбрасываем
VALID = {"HR": (20, 300), "Resp": (2, 80), "Temp": (25, 45), "MAP": (20, 250), "O2Sat": (30, 100)}


def read_sets(root):
    for s in ("a", "b", "c"):
        folder, outcomes = root / f"set-{s}", root / f"Outcomes-{s}.txt"
        archive = root / f"set-{s}.tar.gz"
        if not folder.exists() and archive.exists():
            with tarfile.open(archive) as tar:
                tar.extractall(root, filter="data")
        if folder.exists() and outcomes.exists():
            yield s, folder, outcomes


def main(root):
    rows, static, outs = [], [], []
    for s, folder, outcomes in read_sets(root):
        out = pd.read_csv(outcomes)
        out["patient_id"] = s + "_" + out["RecordID"].astype(str)
        out["set"] = s
        outs.append(out)
        for f in sorted(folder.glob("*.txt")):
            if not f.stem.isdigit():
                continue
            pid = f"{s}_{f.stem}"
            df = pd.read_csv(f)
            df = df[df["Parameter"].notna()]
            hm = df["Time"].str.split(":", expand=True).astype(int)
            minutes = hm[0] * 60 + hm[1]
            first = df[(minutes == 0) & df["Parameter"].isin(STATIC)].drop_duplicates("Parameter")
            static.append({"patient_id": pid, **dict(zip(first["Parameter"], first["Value"]))})
            # час 1 это [00:00, 01:00), всё после 48:00 относится к последнему часу
            df = df.assign(ICULOS=np.minimum(minutes // 60 + 1, H), var=df["Parameter"].map(RENAME))
            df = df[df["var"].notna() & (minutes <= H * 60)]
            for v, (lo, hi) in VALID.items():
                df = df[(df["var"] != v) | df["Value"].between(lo, hi)]
            rows.append(df.assign(patient_id=pid)[["patient_id", "ICULOS", "var", "Value"]])
            
    if not rows:
        sys.exit(f"в {root} не найдены set-a/b/c вместе с Outcomes-*.txt")

    pat = pd.concat(outs).set_index("patient_id").join(pd.DataFrame(static).set_index("patient_id"), how="inner")
    for c in STATIC:
        pat[c] = pat.get(c, pd.Series(np.nan, index=pat.index)).replace(-1, np.nan)

    long = pd.concat(rows, ignore_index=True)
    wide = long.groupby(["patient_id", "ICULOS", "var"])["Value"].mean().unstack("var")
    grid = pd.MultiIndex.from_product([pat.index, range(1, H + 1)], names=["patient_id", "ICULOS"])
    raw = wide.reindex(index=grid, columns=VIT).reset_index()
    raw.columns.name = None

    raw.to_pickle(RAW_PATH)
    pat.to_pickle(PAT_PATH)
    print("пациентов:", len(pat))
    print(pat.groupby("set")["In-hospital_death"].agg(["size", "sum", "mean"]))
    print("доля часов с измерением:")
    print(raw[VIT].notna().mean().round(3).to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "data"))
