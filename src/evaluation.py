"""Rotina de avaliação ÚNICA aplicada a todas as técnicas.

Para cada tentativa:
  1. Ajuste de hiperparâmetros com CV estratificada de 5 folds no conjunto dev
     (mesmos folds para todas as técnicas; nunca usa o holdout nem o ranking do Kaggle).
  2. Com a melhor configuração: AUC de treino e de validação em cada fold e predições
     out-of-fold (OOF), usadas depois no stacking.
  3. Treino em todo o dev -> AUC no holdout (estimativa independente do ajuste).
  4. Re-treino em dev+holdout -> predição do teste -> arquivo de submissão.
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, classification_report,
                             confusion_matrix, log_loss, roc_auc_score, roc_curve)

from .config import FIG, RES, SUB, TAB, TARGET
from .data import full_train, save_json

plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "font.size": 10})


def proba(model, X):
    return model.predict_proba(X)[:, 1]


def youden_threshold(y, p):
    """Limiar que maximiza TPR - FPR, escolhido nas predições OOF (não no holdout)."""
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def run_attempt(name, label, model, X_dev, y_dev, X_hold, y_hold, X_test, test_ids, folds,
                search=None, notes=""):
    """`model`: estimador final (se search=None) ou ignorado se `search` for dado."""
    out = {"name": name, "label": label, "notes": notes}

    # 1) Ajuste de hiperparâmetros (somente dados dev, folds fixos)
    t0 = time.perf_counter()
    if search is not None:
        search.fit(X_dev, y_dev)
        model = clone(search.best_estimator_)
        out["best_params"] = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                              for k, v in search.best_params_.items()}
        cvr = pd.DataFrame(search.cv_results_)
        keep = [c for c in cvr.columns if c.startswith("param_")] + \
               ["mean_test_score", "std_test_score", "mean_train_score", "mean_fit_time", "rank_test_score"]
        cvr[[c for c in keep if c in cvr]].sort_values("rank_test_score") \
            .to_csv(TAB / f"tuning_{name}.csv", index=False)
        out["n_configs_tested"] = int(len(cvr))
    out["tuning_time_s"] = time.perf_counter() - t0

    # 2) CV com a melhor configuração: treino x validação por fold + OOF
    oof = np.zeros(len(y_dev))
    tr_auc, va_auc = [], []
    for tr, va in folds:
        m = clone(model).fit(X_dev.iloc[tr], y_dev[tr])
        tr_auc.append(roc_auc_score(y_dev[tr], proba(m, X_dev.iloc[tr])))
        oof[va] = proba(m, X_dev.iloc[va])
        va_auc.append(roc_auc_score(y_dev[va], oof[va]))
    out.update(cv_train_auc=float(np.mean(tr_auc)), cv_val_auc=float(np.mean(va_auc)),
               cv_val_auc_std=float(np.std(va_auc)), cv_val_auc_folds=[float(a) for a in va_auc],
               oof_auc=float(roc_auc_score(y_dev, oof)))

    # 3) Treino em todo dev -> holdout
    t0 = time.perf_counter()
    m_dev = clone(model).fit(X_dev, y_dev)
    out["fit_time_dev_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    p_hold = proba(m_dev, X_hold)
    out["predict_time_hold_s"] = time.perf_counter() - t0
    out["dev_train_auc"] = float(roc_auc_score(y_dev, proba(m_dev, X_dev)))
    out["holdout_auc"] = float(roc_auc_score(y_hold, p_hold))
    out["holdout_logloss"] = float(log_loss(y_hold, np.clip(p_hold, 1e-7, 1 - 1e-7)))

    thr = youden_threshold(y_dev, oof)
    out["threshold_youden_oof"] = thr
    yhat = (p_hold >= thr).astype(int)
    rep = classification_report(y_hold, yhat, target_names=["Ficou (0)", "Saiu (1)"],
                                output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.round(4).to_csv(TAB / f"class_report_{name}.csv")
    out["holdout_confusion"] = confusion_matrix(y_hold, yhat).tolist()

    # 4) Re-treino em dev+holdout e submissão
    X_full, y_full = full_train(X_dev, y_dev, X_hold, y_hold)
    m_full = clone(model).fit(X_full, y_full)
    p_test = proba(m_full, X_test)
    pd.DataFrame({"id": test_ids, TARGET: p_test}).to_csv(SUB / f"{name}.csv", index=False)

    np.save(RES / f"oof_{name}.npy", oof)
    np.save(RES / f"hold_{name}.npy", p_hold)
    np.save(RES / f"test_{name}.npy", p_test)
    save_json(out, name)
    plot_roc_cm(name, label, y_hold, p_hold, yhat)
    print(f"[{name}] CV treino={out['cv_train_auc']:.4f} | CV val={out['cv_val_auc']:.4f}"
          f"±{out['cv_val_auc_std']:.4f} | holdout={out['holdout_auc']:.4f}")
    return out, m_dev, m_full


def plot_roc_cm(name, label, y, p, yhat):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    RocCurveDisplay.from_predictions(y, p, ax=ax[0], name=label, plot_chance_level=True)
    ax[0].set_title(f"Curva ROC no holdout: {label}")
    ConfusionMatrixDisplay(confusion_matrix(y, yhat), display_labels=["Ficou", "Saiu"]) \
        .plot(ax=ax[1], cmap="Blues", values_format="d", colorbar=False)
    ax[1].set_title("Matriz de confusão (holdout, limiar de Youden)")
    fig.savefig(FIG / f"roc_cm_{name}.png")
    plt.close(fig)


class SingleFeatureScorer(ClassifierMixin, BaseEstimator):
    """Baseline de regra simples: usa um único atributo como escore (sem aprendizado),
    com o sinal escolhido no treino. Serve para conferir se os modelos aprendem algo além
    do óbvio (e se o alvo está correto)."""

    def __init__(self, feature="Age"):
        self.feature = feature

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.sign_ = 1.0 if roc_auc_score(y, X[self.feature]) >= 0.5 else -1.0
        v = X[self.feature].astype(float)
        self.min_, self.max_ = v.min(), v.max()
        return self

    def predict_proba(self, X):
        v = (X[self.feature].astype(float) - self.min_) / (self.max_ - self.min_ + 1e-12)
        s = np.clip(v if self.sign_ > 0 else 1 - v, 0, 1).values
        return np.column_stack([1 - s, s])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
