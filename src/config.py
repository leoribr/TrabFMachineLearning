"""Configurações globais do projeto (caminhos, semente, protocolo de avaliação)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("BANKCHURN_DATA", ROOT / "data"))
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
RES = OUT / "results"      # métricas e predições de cada tentativa
SUB = ROOT / "submissions"

for _d in (DATA, FIG, TAB, RES, SUB):
    _d.mkdir(parents=True, exist_ok=True)

COMPETITION = "playground-series-s4e1"
SEED = 42              # semente fixa usada em TODAS as etapas
TARGET = "Exited"
ID_COL = "id"
N_FOLDS = 5            # validação cruzada estratificada (mesmos folds para todas as técnicas)
HOLDOUT_SIZE = 0.20    # holdout estratificado, nunca usado para escolher hiperparâmetros
METRIC = "roc_auc"     # métrica oficial do desafio: área sob a curva ROC

NUMERIC = ["CreditScore", "Age", "Tenure", "Balance", "EstimatedSalary"]
CATEGORICAL = ["Geography", "Gender", "NumOfProducts"]
BINARY = ["HasCrCard", "IsActiveMember"]
HIGH_CARD = ["Surname"]
DROP = ["id", "CustomerId"]   # identificadores: sem relação causal com o churn
