"""Tentativa 1: modelo linear (regressão logística).
Hiperparâmetros ajustados por GridSearchCV nos folds fixos do dev:
 - representação dos numéricos: padronização simples x splines cúbicas (5 ou 8 nós);
 - força de regularização C (L2)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from src.config import FIG, METRIC, SEED, TAB
from src.data import get_split
from src.evaluation import run_attempt
from src.features import linear_preprocessor

if __name__ == "__main__":
    X_dev, y_dev, X_hold, y_hold, X_test, ids, folds = get_split()
    pipe = Pipeline([("prep", linear_preprocessor()),
                     ("clf", LogisticRegression(max_iter=3000, random_state=SEED))])
    grid = {
        "prep": [linear_preprocessor(use_splines=False),
                 linear_preprocessor(use_splines=True, n_knots=5),
                 linear_preprocessor(use_splines=True, n_knots=8)],
        "clf__C": [0.001, 0.01, 0.1, 1.0, 10.0],
    }
    search = GridSearchCV(pipe, grid, cv=folds, scoring=METRIC, n_jobs=-1,
                          return_train_score=True, refit=True, error_score="raise")
    out, m_dev, _ = run_attempt("logreg", "Regressão Logística", pipe, X_dev, y_dev, X_hold,
                                y_hold, X_test, ids, folds, search=search)

    # Interpretabilidade: maiores coeficientes (atributos padronizados)
    names = m_dev.named_steps["prep"].get_feature_names_out()
    coef = pd.Series(m_dev.named_steps["clf"].coef_[0], index=names)
    coef.sort_values().to_csv(TAB / "logreg_coeficientes.csv")
    top = coef.reindex(coef.abs().sort_values(ascending=False).index[:20]).sort_values()
    fig, ax = plt.subplots(figsize=(7, 6))
    top.plot.barh(ax=ax, color=["#C44E52" if v > 0 else "#4C72B0" for v in top])
    ax.set_title("Regressão Logística: 20 maiores coeficientes\n(positivo = aumenta a chance de churn)")
    ax.axvline(0, c="k", lw=.8)
    fig.savefig(FIG / "logreg_coeficientes.png"); plt.close(fig)
