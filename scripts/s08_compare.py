"""Comparação crítica: tabela e gráficos de treino x validação x holdout x Kaggle."""
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from src.config import FIG, RES, TAB
from src.data import get_split, load_json

NAMES = ["baseline_dummy", "baseline_idade", "logreg", "lightgbm", "mlp", "stacking"]

if __name__ == "__main__":
    rows = []
    for n in NAMES:
        r = load_json(n)
        rows.append({"id": n, "Técnica": r["label"], "AUC treino (CV)": r["cv_train_auc"],
                     "AUC validação (CV)": r["cv_val_auc"], "DP validação": r["cv_val_auc_std"],
                     "AUC holdout": r["holdout_auc"], "Log loss holdout": r.get("holdout_logloss"),
                     "Tempo de ajuste (s)": r.get("tuning_time_s"),
                     "Tempo de treino (s)": r.get("fit_time_dev_s"),
                     "Configurações testadas": r.get("n_configs_tested")})
    df = pd.DataFrame(rows)
    df["Gap treino-validação"] = df["AUC treino (CV)"] - df["AUC validação (CV)"]

    ks = TAB / "kaggle_scores.csv"
    if ks.exists():
        k = pd.read_csv(ks)
        k["id"] = k["arquivo"].astype(str).str.replace(".csv", "", regex=False)
        k = k.drop_duplicates("id")  # a API lista da mais recente para a mais antiga
        df = df.merge(k[["id", "public", "private"]], on="id", how="left") \
               .rename(columns={"public": "Kaggle público", "private": "Kaggle privado"})
    else:
        df["Kaggle público"] = np.nan; df["Kaggle privado"] = np.nan
        print("AVISO: kaggle_scores.csv ainda não existe; colunas do Kaggle ficarão vazias.")
    df.round(5).to_csv(TAB / "comparacao.csv", index=False)
    print(df.round(4).to_string())

    # Gráfico de barras: treino x validação x holdout x Kaggle
    cols = ["AUC treino (CV)", "AUC validação (CV)", "AUC holdout", "Kaggle público", "Kaggle privado"]
    d = df.set_index("Técnica")[cols]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    d.index = [textwrap.fill(i, 14) for i in d.index]
    d.plot.bar(ax=ax, width=.82, legend=False)
    ax.set_ylim(0.45, 1.0)  # eixo começa em 0,45 para mostrar o baseline Dummy (0,5)
    ax.set_ylabel("ROC AUC (maior = melhor)")
    ax.set_title("Comparação das técnicas: treino, validação, holdout e Kaggle")
    ax.tick_params(axis="x", rotation=0); ax.set_xlabel("")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=8)
    fig.subplots_adjust(bottom=0.25)
    fig.savefig(FIG / "comparacao_barras.png"); plt.close(fig)

    # Zoom nas técnicas (exclui baselines), com barras de erro da CV
    t = df.iloc[2:]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(t)); w = .16
    for i, c in enumerate(cols):
        ax.bar(x + (i - 2) * w, t[c], w, label=c,
               yerr=t["DP validação"] if c == "AUC validação (CV)" else None, capsize=3)
    ax.set_xticks(x); ax.set_xticklabels(t["Técnica"])
    vals = t[cols].values.astype(float)
    ax.set_ylim(np.nanmin(vals) - 0.004, np.nanmax(vals) + 0.003)
    ax.set_ylabel("ROC AUC (maior = melhor)")
    ax.set_title("Técnicas (zoom no eixo y): treino x validação x Kaggle")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=8)
    fig.subplots_adjust(bottom=0.2)
    fig.savefig(FIG / "comparacao_zoom.png"); plt.close(fig)

    # Curvas ROC de todas as técnicas no holdout
    _, _, _, y_hold, *_ = get_split()
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for n, lab in zip(df["id"], df["Técnica"]):
        p = np.load(RES / f"hold_{n}.npy")
        fpr, tpr, _ = roc_curve(y_hold, p)
        ax.plot(fpr, tpr, label=f"{lab} ({load_json(n)['holdout_auc']:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=.8)
    ax.set_xlabel("Taxa de falsos positivos"); ax.set_ylabel("Taxa de verdadeiros positivos")
    ax.set_title("Curvas ROC no holdout"); ax.legend(fontsize=7)
    fig.savefig(FIG / "comparacao_roc.png"); plt.close(fig)

    # Estabilidade: AUC de validação por fold
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for n, lab in zip(df["id"][2:], df["Técnica"][2:]):
        ax.plot(range(1, 6), load_json(n)["cv_val_auc_folds"], marker="o", label=lab)
    ax.set_xlabel("Fold"); ax.set_ylabel("AUC de validação"); ax.set_xticks(range(1, 6))
    ax.set_title("AUC de validação por fold (mesmos folds para todas)"); ax.legend(fontsize=8)
    fig.savefig(FIG / "comparacao_folds.png"); plt.close(fig)

    # Boxplot da AUC de validação nos 5 folds, com baseline da idade como referência
    tecn = list(zip(df["id"][2:], df["Técnica"][2:]))
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.boxplot([load_json(n)["cv_val_auc_folds"] for n, _ in tecn], showmeans=True)
    ax.set_xticks(range(1, len(tecn) + 1)); ax.set_xticklabels([lab for _, lab in tecn])
    ax.set_ylabel("ROC AUC de validação (maior = melhor)")
    ax.set_title("Distribuição da AUC de validação nos 5 folds (triângulo = média)")
    fig.savefig(FIG / "comparacao_boxplot_folds.png"); plt.close(fig)
