"""Submissões ao Kaggle (submissão tardia) e coleta das pontuações pública e privada.

Uso:
  python -m scripts.s07_kaggle submit   # envia todos os arquivos de submissions/
  python -m scripts.s07_kaggle scores   # baixa a lista de submissões -> outputs/tables/kaggle_scores.csv

Se preferir enviar manualmente pelo site, envie os .csv de submissions/ e preencha
outputs/tables/kaggle_scores.csv (colunas: arquivo, public, private).
"""
import sys

import pandas as pd

from src.config import COMPETITION, SUB, TAB

ORDER = ["baseline_dummy", "baseline_idade", "logreg", "lightgbm", "mlp", "stacking"]
MSG = {"baseline_dummy": "Baseline Dummy (prior)", "baseline_idade": "Baseline regra da idade",
       "logreg": "Tentativa 1 - Regressao Logistica", "lightgbm": "Tentativa 2 - LightGBM",
       "mlp": "Tentativa 3 - MLP", "stacking": "Tentativa 4 - Stacking"}


def api():
    from kaggle.api.kaggle_api_extended import KaggleApi
    a = KaggleApi(); a.authenticate(); return a


def submit():
    a = api()
    for n in ORDER:
        f = SUB / f"{n}.csv"
        if f.exists():
            print("Enviando", f.name)
            a.competition_submit(str(f), MSG[n], COMPETITION)


def scores():
    subs = api().competition_submissions(COMPETITION)
    rows = []
    for s in subs:
        g = lambda *ks: next((getattr(s, k) for k in ks if getattr(s, k, None) is not None), None)
        rows.append({"arquivo": g("file_name", "fileName"), "descricao": g("description"),
                     "data": str(g("date")), "status": str(g("status")),
                     "public": g("public_score", "publicScore"),
                     "private": g("private_score", "privateScore")})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "kaggle_scores.csv", index=False)
    print(df.to_string())


if __name__ == "__main__":
    {"submit": submit, "scores": scores}[sys.argv[1] if len(sys.argv) > 1 else "scores"]()
