"""Análise exploratória. Gera figuras em outputs/figures e tabelas em outputs/tables.
Toda a EDA de relação com o alvo usa apenas o conjunto de TREINO do Kaggle (train.csv)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from src.config import FIG, NUMERIC, TAB, TARGET
from src.data import load_raw, save_json

plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "font.size": 10})
COLORS = {0: "#4C72B0", 1: "#DD8452"}

train, test = load_raw()
summary = {"n_train": len(train), "n_test": len(test), "n_cols": train.shape[1]}

# 1. Tipos, ausentes e cardinalidade
info = pd.DataFrame({
    "tipo": train.dtypes.astype(str),
    "ausentes_treino": train.isna().sum(),
    "ausentes_teste": test.reindex(columns=train.columns).isna().sum(),
    "valores_distintos": train.nunique(),
    "exemplo": train.iloc[0],
})
info.to_csv(TAB / "eda_atributos.csv")
summary["total_missing"] = int(train.isna().sum().sum() + test.isna().sum().sum())
summary["duplicated_rows_no_id"] = int(train.drop(columns=["id"]).duplicated().sum())

# 2. Desbalanceamento
rate = train[TARGET].mean()
summary["churn_rate"] = float(rate)
fig, ax = plt.subplots(figsize=(4, 3))
train[TARGET].value_counts().sort_index().plot.bar(ax=ax, color=[COLORS[0], COLORS[1]])
ax.set_xticklabels(["Ficou (0)", "Saiu (1)"], rotation=0)
ax.set_ylabel("Clientes")
ax.set_title(f"Distribuição do alvo (churn = {rate:.1%})")
fig.savefig(FIG / "eda_alvo.png"); plt.close(fig)

# 3. Estatísticas descritivas
train[NUMERIC + ["NumOfProducts"]].describe().T.round(2).to_csv(TAB / "eda_descritivas.csv")
summary["balance_zero_frac"] = float((train["Balance"] == 0).mean())

# 4. Distribuições numéricas por classe
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, col in zip(axes.ravel(), NUMERIC):
    for k in (0, 1):
        ax.hist(train.loc[train[TARGET] == k, col], bins=50, alpha=.55, density=True,
                color=COLORS[k], label=["Ficou", "Saiu"][k])
    ax.set_title(col); ax.legend()
axes.ravel()[-1].axis("off")
fig.suptitle("Distribuições dos atributos numéricos por classe (densidade)")
fig.savefig(FIG / "eda_numericas.png"); plt.close(fig)

# 5. Taxa de churn por categoria (com tamanho de cada grupo)
cats = ["Geography", "Gender", "NumOfProducts", "IsActiveMember", "HasCrCard", "Tenure"]
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
rows = []
for ax, col in zip(axes.ravel(), cats):
    g = train.groupby(col)[TARGET].agg(["mean", "size"])
    ax.bar(g.index.astype(str), g["mean"], color="#55A868")
    ax.axhline(rate, ls="--", c="k", lw=1, label="média geral")
    for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
        if len(g) > 4:  # muitas barras: rótulo só com a taxa
            ax.text(i, m, f"{m:.0%}", ha="center", va="bottom", fontsize=7); continue
        ax.text(i, m, f"{m:.0%}\nn={n}", ha="center", va="bottom", fontsize=7)
    ax.set_title(f"Taxa de churn por {col}"); ax.set_ylim(0, min(1, g["mean"].max() * 1.35))
    ax.legend(fontsize=7)
    for v, (m, n) in g.iterrows():
        rows.append({"atributo": col, "valor": v, "taxa_churn": m, "n": n})
fig.tight_layout()
fig.savefig(FIG / "eda_categoricas.png"); plt.close(fig)
pd.DataFrame(rows).to_csv(TAB / "eda_taxa_por_categoria.csv", index=False)

# 6. Churn por faixa de idade (relação não linear) e por Balance zero
train["_faixa_idade"] = pd.cut(train["Age"], [17, 25, 30, 35, 40, 45, 50, 55, 60, 70, 100])
age = train.groupby("_faixa_idade", observed=True)[TARGET].agg(["mean", "size"])
age.to_csv(TAB / "eda_churn_idade.csv")
bz = train.groupby(train["Balance"] == 0)[TARGET].mean()
summary["churn_balance_zero"] = float(bz[True]); summary["churn_balance_pos"] = float(bz[False])
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(age.index.astype(str), age["mean"], marker="o")
ax[0].set_title("Taxa de churn por faixa de idade"); ax[0].tick_params(axis="x", rotation=45)
ax[0].set_ylabel("taxa de churn")
ax[1].bar(["Balance = 0", "Balance > 0"], [bz[True], bz[False]], color=["#8172B2", "#937860"])
ax[1].set_title("Taxa de churn por saldo zerado")
fig.savefig(FIG / "eda_idade_saldo.png"); plt.close(fig)

# 7. Poder discriminativo univariado (AUC de cada atributo sozinho)
uni = []
for col in NUMERIC + ["NumOfProducts", "IsActiveMember", "HasCrCard", "CustomerId", "id"]:
    a = roc_auc_score(train[TARGET], train[col])
    uni.append({"atributo": col, "auc_univariada": max(a, 1 - a), "sinal": "+" if a >= .5 else "-"})
for col in ["Geography", "Gender"]:  # codifica pela taxa de churn (somente descritivo)
    enc = train[col].map(train.groupby(col)[TARGET].mean())
    uni.append({"atributo": col, "auc_univariada": roc_auc_score(train[TARGET], enc), "sinal": "cat"})
uni = pd.DataFrame(uni).sort_values("auc_univariada", ascending=False)
uni.to_csv(TAB / "eda_auc_univariada.csv", index=False)
summary["auc_univariada"] = dict(zip(uni["atributo"], uni["auc_univariada"].round(4)))

# 8. Correlação (Spearman) entre numéricos e alvo
corr = train[NUMERIC + ["NumOfProducts", "HasCrCard", "IsActiveMember", TARGET]].corr("spearman")
fig, ax = plt.subplots(figsize=(7, 5.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
ax.set_title("Correlação de Spearman")
fig.savefig(FIG / "eda_correlacao.png"); plt.close(fig)

# 9. Surname: alta cardinalidade
sur = train.groupby("Surname")[TARGET].agg(["mean", "size"])
summary["surname_unique"] = int(train["Surname"].nunique())
summary["surname_top_freq"] = int(sur["size"].max())
summary["surname_test_unseen_frac"] = float((~test["Surname"].isin(train["Surname"])).mean())
summary["customerid_unique"] = int(train["CustomerId"].nunique())

# 10. Treino x teste: mesma distribuição? (KS por atributo numérico)
ks = [{"atributo": c, "ks": ks_2samp(train[c], test[c]).statistic} for c in NUMERIC]
pd.DataFrame(ks).to_csv(TAB / "eda_ks_treino_teste.csv", index=False)
summary["max_ks_train_test"] = float(max(k["ks"] for k in ks))

save_json(summary, "eda_summary")
print(pd.Series(summary).to_string())
