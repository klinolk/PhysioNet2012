import pandas as pd

H = 48 # история
T = 30 # горизонт, дни после 48-го часа
MIN_ROWS = 24 # минимум часов с хотя бы одним измерением
FIRST_HOUR = 1 # с какого часа считаются агрегаты

# исход
OUTCOME = "death30"

VIT = ["HR", "Resp", "Temp", "MAP", "O2Sat"]
FLAGS = ["tachycardia", "tachypnea", "temp_abnormal", "hypotension", "hypoxemia"]

RAW_PATH = "c2012_hourly.pkl"
PAT_PATH = "c2012_patients.pkl"
LANDMARK_PATH = "landmark.pkl"


def load_raw():
    """почасовая сетка 1..H всех пациентов, отсортированная по пациенту и часу"""
    return pd.read_pickle(RAW_PATH).sort_values(["patient_id", "ICULOS"]).reset_index(drop=True)


def state_flags(df):
    """
    признаки состояний по порогам
    df - столбцы VIT
    пропуск значения - False
    """
    return pd.DataFrame({
        "tachycardia": df["HR"] > 90,
        "tachypnea": df["Resp"] > 20,
        "temp_abnormal": (df["Temp"] > 38) | (df["Temp"] < 36),
        "hypotension": df["MAP"] < 65,
        "hypoxemia": df["O2Sat"] < 92,
    }, index=df.index)


def window_flags(raw, ids):
    """
    окно истории для пациентов
      w - часовые строки окна с витальными показателями
      flags - признаки состояний
      n_meas - число часов с реальным измерением каждого показателя
    пропуск значения - признака нет
    """
    mask = raw["patient_id"].isin(ids) & (raw["ICULOS"] <= H) & (raw["ICULOS"] >= FIRST_HOUR)
    w = raw.loc[mask, ["patient_id", "ICULOS"] + VIT].copy()
    n_meas = w.groupby("patient_id")[VIT].count().add_prefix("n_meas_")
    w[VIT] = w.groupby("patient_id")[VIT].ffill(limit=6)
    flags = state_flags(w)
    return w, flags, n_meas
