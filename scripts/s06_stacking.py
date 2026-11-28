"""Tentativa extra: stacking das três técnicas.
Meta-modelo = regressão logística sobre o logit das predições OUT-OF-FOLD (dev) dos três
modelos de base. Como as OOF de cada linha vêm de modelos que não viram essa linha, o
meta-modelo não aprende com predições "vazadas".
 - holdout: meta-modelo aplicado às predições dos modelos de base treinados no dev;
 - teste: meta-modelo aplicado às predições dos modelos de base re-treinados em dev+holdout."""
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from src.config import RES, SUB, TAB, TARGET
from src.data import get_split, save_json
from src.evaluation import plot_roc_cm, youden_threshold

BASE = ["logreg", "lightgbm", "mlp"]

if __name__ == "__main__":
    X_dev, y_dev, X_hold, y_hold, X_test, ids, folds = get_split()

    def stack(kind):
        return logit(np.clip(np.column_stack([np.load(RES / f"{kind}_{b}.npy") for b in BASE]), 1e-6, 1 - 1e-6))
    Z_dev, Z_hold, Z_test = stack("oof"), stack("hold"), stack("test")

    pd.DataFrame(Z_dev, columns=BASE).corr("spearman").round(4).to_csv(TAB / "correlacao_oof_modelos.csv")

    meta = LogisticRegression(C=1.0)
    oof = np.zeros(len(y_dev)); tr_auc, va_auc = [], []
    for tr, va in folds:
        m = LogisticRegression(C=1.0).fit(Z_dev[tr], y_dev[tr])
        tr_auc.append(roc_auc_score(y_dev[tr], m.predict_proba(Z_dev[tr])[:, 1]))
        oof[va] = m.predict_proba(Z_dev[va])[:, 1]
        va_auc.append(roc_auc_score(y_dev[va], oof[va]))
    meta.fit(Z_dev, y_dev)
    p_hold = meta.predict_proba(Z_hold)[:, 1]
    p_test = meta.predict_proba(Z_test)[:, 1]

    # comparação: média simples das probabilidades (sem pesos aprendidos)
    avg_hold = np.mean([np.load(RES / f"hold_{b}.npy") for b in BASE], axis=0)

    thr = youden_threshold(y_dev, oof)
    yhat = (p_hold >= thr).astype(int)
    out = {"name": "stacking", "label": "Stacking",
           "meta_coef": dict(zip(BASE, meta.coef_[0].round(4).tolist())),
           "cv_train_auc": float(np.mean(tr_auc)), "cv_val_auc": float(np.mean(va_auc)),
           "cv_val_auc_std": float(np.std(va_auc)), "cv_val_auc_folds": va_auc,
           "oof_auc": float(roc_auc_score(y_dev, oof)),
           "dev_train_auc": float(roc_auc_score(y_dev, meta.predict_proba(Z_dev)[:, 1])),
           "holdout_auc": float(roc_auc_score(y_hold, p_hold)),
           "holdout_logloss": float(log_loss(y_hold, p_hold)),
           "holdout_auc_media_simples": float(roc_auc_score(y_hold, avg_hold)),
           "threshold_youden_oof": thr, "tuning_time_s": 0.0}
    np.save(RES / "oof_stacking.npy", oof); np.save(RES / "hold_stacking.npy", p_hold)
    np.save(RES / "test_stacking.npy", p_test)
    pd.DataFrame({"id": ids, TARGET: p_test}).to_csv(SUB / "stacking.csv", index=False)
    plot_roc_cm("stacking", "Stacking", y_hold, p_hold, yhat)
    from sklearn.metrics import classification_report, confusion_matrix
    out["holdout_confusion"] = confusion_matrix(y_hold, yhat).tolist()
    pd.DataFrame(classification_report(y_hold, yhat, target_names=["Ficou (0)", "Saiu (1)"],
                                       output_dict=True)).T.round(4).to_csv(TAB / "class_report_stacking.csv")
    save_json(out, "stacking")
    print(f"[stacking] CV val={out['cv_val_auc']:.4f} | holdout={out['holdout_auc']:.4f} | "
          f"média simples holdout={out['holdout_auc_media_simples']:.4f} | pesos={out['meta_coef']}")
