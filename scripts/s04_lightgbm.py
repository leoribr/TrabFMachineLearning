"""Tentativa 2: ensemble de árvores com gradient boosting (LightGBM).
Hiperparâmetros por RandomizedSearchCV (30 configurações) nos folds fixos do dev."""
import matplotlib
matplotlib.use("Agg")
import lightgbm as lgb
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from src.config import FIG, METRIC, SEED, TAB
from src.data import get_split
from src.evaluation import run_attempt
from src.features import tree_preprocessor

if __name__ == "__main__":
    X_dev, y_dev, X_hold, y_hold, X_test, ids, folds = get_split()
    pipe = Pipeline([("prep", tree_preprocessor()),
                     ("clf", lgb.LGBMClassifier(random_state=SEED, n_jobs=4, verbose=-1,
                                                subsample_freq=1))])
    dist = {
        "clf__n_estimators": [200, 400, 700, 1000],
        "clf__learning_rate": [0.01, 0.02, 0.03, 0.05, 0.1],
        "clf__num_leaves": [7, 15, 31, 63, 127],
        "clf__min_child_samples": [20, 50, 100, 200],
        "clf__subsample": [0.6, 0.8, 1.0],
        "clf__colsample_bytree": [0.4, 0.6, 0.8, 1.0],
        "clf__reg_lambda": [0.0, 1.0, 5.0, 10.0],
    }
    search = RandomizedSearchCV(pipe, dist, n_iter=30, cv=folds, scoring=METRIC, n_jobs=4,
                                random_state=SEED, return_train_score=True, refit=True, error_score="raise")
    out, m_dev, _ = run_attempt("lightgbm", "LightGBM", pipe, X_dev, y_dev, X_hold, y_hold,
                                X_test, ids, folds, search=search)

    # Importância dos atributos (ganho)
    clf = m_dev.named_steps["clf"]
    imp = pd.Series(clf.booster_.feature_importance("gain"),
                    index=m_dev.named_steps["prep"].get_feature_names_out())
    imp = (imp / imp.sum()).sort_values()
    imp.to_csv(TAB / "lightgbm_importancia.csv")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    imp.plot.barh(ax=ax, color="#55A868")
    ax.set_title("LightGBM: importância por ganho (fração do total)")
    fig.savefig(FIG / "lightgbm_importancia.png"); plt.close(fig)

    # Curva de aprendizado por iteração de boosting no fold 1 (treino x validação)
    tr, va = folds[0]
    # ATENÇÃO: fit_transform no treino (e não fit + transform). O TargetEncoder só aplica o
    # cross-fitting interno em fit_transform; usar transform nas linhas de treino codificaria
    # cada sobrenome com o próprio alvo da linha (vazamento), inflando a AUC de treino.
    prep = clone(m_dev.named_steps["prep"])
    Xtr = prep.fit_transform(X_dev.iloc[tr], y_dev[tr])
    Xva = prep.transform(X_dev.iloc[va])
    params = clf.get_params() | {"n_estimators": 2000}
    m = lgb.LGBMClassifier(**params).fit(Xtr, y_dev[tr], eval_set=[(Xtr, y_dev[tr]), (Xva, y_dev[va])],
                                         eval_names=["treino", "validação"], eval_metric="auc")
    ev = m.evals_result_
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ev["treino"]["auc"], label="treino"); ax.plot(ev["validação"]["auc"], label="validação")
    ax.axvline(out["best_params"]["clf__n_estimators"], ls="--", c="gray",
               label="n_estimators escolhido")
    ax.set_xlabel("Iteração (número de árvores)"); ax.set_ylabel("AUC (maior = melhor)")
    ax.set_title("LightGBM: AUC por iteração (fold 1)"); ax.legend()
    fig.savefig(FIG / "lightgbm_curva_iteracoes.png"); plt.close(fig)
    pd.DataFrame({"auc_treino": ev["treino"]["auc"], "auc_val": ev["validação"]["auc"]}) \
        .to_csv(TAB / "lightgbm_curva_iteracoes.csv", index_label="iteracao")
