"""Carga de datos y separación train / validation / test (misma que en el TP1)."""
import json
from datetime import datetime

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (DATA_PROCESSED, DATA_RAW, INDEX_COL, RANDOM_STATE, RAW_FEATURES,
                     TARGET, TEST_SIZE, VAL_SIZE)


def load_raw(path=DATA_RAW) -> pd.DataFrame:
    """Lee cs-training.csv y quita la columna índice. NO aplica ninguna limpieza (eso va en el pipeline)."""
    df = pd.read_csv(path)
    return df.drop(columns=[INDEX_COL], errors="ignore")


def split_data(df: pd.DataFrame):
    """70/15/15 estratificado por la variable objetivo, idéntico al TP1 (mismo random_state)."""
    X, y = df[RAW_FEATURES], df[TARGET]
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=VAL_SIZE / (1 - TEST_SIZE), random_state=RANDOM_STATE, stratify=y_tv)
    return X_train, X_val, X_test, y_train, y_val, y_test


def save_split_manifest(X_train, X_val, X_test, y_train, y_val, y_test, path=None):
    """Guarda un manifest con tamaños y tasas (los CSV completos se reconstruyen desde data/raw)."""
    path = path or DATA_PROCESSED / "manifest.json"
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    info = {
        "generado": datetime.now().isoformat(timespec="seconds"),
        "random_state": RANDOM_STATE,
        "split": {n: {"filas": int(len(x)), "tasa_mora": round(float(y.mean()), 5)}
                  for n, x, y in [("train", X_train, y_train), ("validation", X_val, y_val), ("test", X_test, y_test)]},
    }
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return info
