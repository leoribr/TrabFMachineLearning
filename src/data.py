"""Leitura dos dados e definição do protocolo único de avaliação."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from .config import DATA, HOLDOUT_SIZE, N_FOLDS, RES, SEED, TARGET


def load_raw():
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    return train, test


def add_row_features(df: pd.DataFrame) -> pd.DataFrame:
    """Atributos calculados linha a linha (não usam estatísticas do conjunto,
    portanto não há risco de vazamento). Motivação na EDA:
    - Balance tem grande massa em zero, com taxa de churn diferente -> indicador.
    - NumOfProducts tem relação NÃO monotônica com o alvo -> tratado como categoria.
    """
    df = df.copy()
    df["BalanceZero"] = (df["Balance"] == 0).astype(int)
    df["NumOfProducts"] = df["NumOfProducts"].astype(str)
    df["Surname"] = df["Surname"].astype(str)
    return df


def get_split():
    """Retorna (X_dev, y_dev, X_hold, y_hold, X_test, test_ids, folds).

    - dev (80%): ajuste de hiperparâmetros via CV de 5 folds (mesmos folds para todos).
    - holdout (20%): avaliação final, independente da escolha de hiperparâmetros.
    - O modelo final de cada técnica é re-treinado em dev+holdout para a submissão.
    """
    train, test = load_raw()
    train = add_row_features(train)
    test = add_row_features(test)
    y = train[TARGET].values
    X = train.drop(columns=[TARGET])
    X_dev, X_hold, y_dev, y_hold = train_test_split(
        X, y, test_size=HOLDOUT_SIZE, stratify=y, random_state=SEED
    )
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(skf.split(X_dev, y_dev))
    return X_dev, y_dev, X_hold, y_hold, test, test["id"].values, folds


def save_json(obj, name):
    with open(RES / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)


def load_json(name):
    with open(RES / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)


def full_train(X_dev, y_dev, X_hold, y_hold):
    return pd.concat([X_dev, X_hold]), np.concatenate([y_dev, y_hold])
