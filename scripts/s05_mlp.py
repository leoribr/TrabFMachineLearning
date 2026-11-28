"""Tentativa 3: rede neural (perceptron multicamadas).
Usa o MLPClassifier do scikit-learn treinado época a época, com early stopping pela log loss
de uma validação interna separada do treino (ver src/models.py).
Hiperparâmetros por RandomizedSearchCV (12 configurações) nos folds fixos do dev."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from src.config import FIG, METRIC, SEED, TAB
from src.data import get_split, load_json, save_json
from src.evaluation import run_attempt
from src.features import mlp_preprocessor
from src.models import EarlyStoppingMLP

if __name__ == "__main__":
    X_dev, y_dev, X_hold, y_hold, X_test, ids, folds = get_split()
    pipe = Pipeline([("prep", mlp_preprocessor()),
                     ("clf", EarlyStoppingMLP(random_state=SEED))])
    dist = {
        "clf__hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64), (128, 64, 32)],
        "clf__alpha": [1e-5, 1e-4, 1e-3, 1e-2],
        "clf__learning_rate_init": [3e-4, 1e-3, 3e-3],
        "clf__batch_size": [256, 512, 1024],
    }
    search = RandomizedSearchCV(pipe, dist, n_iter=12, cv=folds, scoring=METRIC, n_jobs=-1,
                                random_state=SEED, return_train_score=True, refit=True, error_score="raise")
    out, m_dev, _ = run_attempt("mlp", "Rede Neural (MLP)", pipe, X_dev, y_dev, X_hold, y_hold,
                                X_test, ids, folds, search=search)

    # Curvas de perda por época do modelo escolhido (treinado no dev)
    clf = m_dev.named_steps["clf"]
    curves = pd.DataFrame({"epoca": range(1, clf.n_epochs_ + 1),
                           "loss_treino": clf.train_loss_curve_, "loss_validacao": clf.val_loss_curve_,
                           "auc_treino": clf.train_auc_curve_, "auc_validacao": clf.val_auc_curve_})
    curves.to_csv(TAB / "mlp_curva_epocas.csv", index=False)
    out = load_json("mlp") | {"best_epoch": int(clf.best_epoch_), "n_epochs": int(clf.n_epochs_)}
    save_json(out, "mlp")

    # Perda (erro: menor = melhor) e métrica (AUC: maior = melhor) por época, treino x validação
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(curves["epoca"], curves["loss_treino"], label="treino")
    ax[0].plot(curves["epoca"], curves["loss_validacao"], label="validação interna (10% do dev)")
    ax[0].set_ylabel("Log loss (menor = melhor)"); ax[0].set_title("Perda por época")
    ax[1].plot(curves["epoca"], curves["auc_treino"], label="treino")
    ax[1].plot(curves["epoca"], curves["auc_validacao"], label="validação interna (10% do dev)")
    ax[1].set_ylabel("ROC AUC (maior = melhor)"); ax[1].set_title("Métrica oficial (AUC) por época")
    for a_ in ax:
        a_.axvline(clf.best_epoch_, ls="--", c="gray", label=f"melhor época ({clf.best_epoch_})")
        a_.set_xlabel("Época"); a_.legend(fontsize=8)
    fig.suptitle("MLP escolhida: early stopping pela log loss de validação (paciência = 10)")
    fig.tight_layout(); fig.savefig(FIG / "mlp_curvas_perda.png"); plt.close(fig)
