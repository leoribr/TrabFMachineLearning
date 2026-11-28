"""Gera o relatório analítico (report/ML_Kaggle_Rodolfo_Ribeiro.docx), seguindo o modelo da disciplina.

Todos os números vêm de outputs/results/*.json e outputs/tables/*.csv, produzidos pelos scripts
s01 a s08. Rodar depois de s08_compare (com as notas do Kaggle).
Campos entre [colchetes] devem ser completados pela dupla antes de exportar para PDF.
"""
import json
import platform
from pathlib import Path

import lightgbm
import numpy
import pandas as pd
import sklearn
from docx.shared import Pt

from src.config import FIG, RES, ROOT, TAB
from src.docx_helpers import Report, fmt, pct

GITHUB = "https://github.com/leoribr/TrabFMachineLearning"
DESAFIO = "https://www.kaggle.com/competitions/playground-series-s4e1"
IMG = ROOT / "report" / "img"

# Ordem de aparição no documento: permite citar "Figura N"/"Tabela N" antes de inseri-las.
FIGS = ["eda_alvo", "eda_numericas", "eda_categoricas", "eda_idade_saldo",
        "logreg_coef", "roc_logreg", "lgbm_imp", "lgbm_curva", "roc_lgbm", "mlp_curvas", "roc_mlp",
        "comp_zoom", "comp_box",
        "kaggle_1", "kaggle_2", "kaggle_3", "comp_barras", "comp_folds", "roc_stack", "comp_roc", "eda_corr"]
TABS = ["ident", "dicionario", "achados", "prep", "ambiente", "res_logreg", "res_lgbm", "res_mlp", "res_stack",
        "comparacao", "qualitativa", "por_classe", "kaggle_api", "codigo", "espaco_busca", "grade_lr"]


def F(k):
    return f"Figura {FIGS.index(k) + 1}"


def T(k):
    return f"Tabela {TABS.index(k) + 1}"


def J(n):
    return json.load(open(RES / f"{n}.json", encoding="utf-8"))


eda = J("eda_summary")
R = {n: J(n) for n in ["baseline_dummy", "baseline_idade", "logreg", "lightgbm", "mlp", "stacking"]}
lr, gb, mlp, st, bi = R["logreg"], R["lightgbm"], R["mlp"], R["stacking"], R["baseline_idade"]
comp = pd.read_csv(TAB / "comparacao.csv").set_index("id")
cat = pd.read_csv(TAB / "eda_taxa_por_categoria.csv")
age = pd.read_csv(TAB / "eda_churn_idade.csv")
desc = pd.read_csv(TAB / "eda_descritivas.csv", index_col=0)
tun_lr = pd.read_csv(TAB / "tuning_logreg.csv")
tun_gb = pd.read_csv(TAB / "tuning_lightgbm.csv")
tun_mlp = pd.read_csv(TAB / "tuning_mlp.csv")
imp = pd.read_csv(TAB / "lightgbm_importancia.csv", index_col=0).iloc[:, 0]
curve = pd.read_csv(TAB / "lightgbm_curva_iteracoes.csv")
mlpc = pd.read_csv(TAB / "mlp_curva_epocas.csv")
corr = pd.read_csv(TAB / "correlacao_oof_modelos.csv", index_col=0)
ks = pd.read_csv(TAB / "kaggle_scores.csv")
coef = pd.read_csv(TAB / "logreg_coeficientes.csv", index_col=0).iloc[:, 0]
AU = eda["auc_univariada"]


def rate(attr, val):
    r = cat[(cat.atributo == attr) & (cat.valor.astype(str) == str(val))]
    return float(r.taxa_churn.iloc[0])


def K(n, col):
    return comp.loc[n, col]


def cr(n):
    return pd.read_csv(TAB / f"class_report_{n}.csv", index_col=0)


tun_lr["rep"] = tun_lr["param_prep"].apply(
    lambda s: "splines (8 nós)" if "n_knots=8" in s else ("splines (5 nós)" if "Spline" in s else "padronização"))
lr_by_rep = tun_lr.groupby("rep")["mean_test_score"].max()
gain_spline = lr_by_rep["splines (8 nós)"] - lr_by_rep["padronização"]
age_peak = age.loc[age["mean"].idxmax()]
peak_it = int(curve.auc_val.idxmax()) + 1
best_ep = mlp["best_epoch"]
mlp_at_best = mlpc.iloc[best_ep - 1]
to_brt = lambda s: pd.to_datetime(s).tz_localize("UTC").tz_convert("America/Sao_Paulo")
sub_date = to_brt(ks["data"].iloc[0]).strftime("%d/%m/%Y")
base = K("baseline_idade", "AUC validação (CV)")

rep = Report()
d = rep.doc
_fig, _tab = rep.fig, rep.table


def fig(key, path, caption, width=15.5):
    assert FIGS[rep.nfig] == key, f"ordem de figuras: esperado {FIGS[rep.nfig]}, veio {key}"
    _fig(path, caption, width)


def table(key, df, caption, **kw):
    assert TABS[rep.ntab] == key, f"ordem de tabelas: esperado {TABS[rep.ntab]}, veio {key}"
    _tab(df, caption, **kw)


def item(label, text):
    rep.p(text, bold_prefix=label + " ")


# ================================================================ Identificação
p = d.add_paragraph(); p.alignment = 1
p.add_run("Universidade de Passo Fundo · [Curso] · Machine Learning · Prof. Diego Inácio Patricio · 2026/2").font.size = Pt(10)
t = d.add_paragraph(); t.alignment = 1
r = t.add_run("Previsão de churn bancário: comparação entre regressão logística, gradient boosting (LightGBM) "
              "e rede neural (MLP)")
r.bold = True; r.font.size = Pt(15)
table("ident", pd.DataFrame([
    ["Integrante 1", "Guilherme Rodolfo, matrícula [matrícula], usuário Kaggle: guirodolfo"],
    ["Integrante 2", "Leonardo Ribeiro, matrícula [matrícula], usuário Kaggle: [usuário]"],
    ["Desafio", "Binary Classification with a Bank Churn Dataset, Playground Series S4E1 (submissão tardia)"],
    ["Link do desafio", DESAFIO],
    ["Repositório", GITHUB],
    ["Vídeo", "[URL do vídeo]"],
    ["Melhor pontuação pública", f"{fmt(K('stacking', 'Kaggle público'), 5)} (privada {fmt(K('stacking', 'Kaggle privado'), 5)}), "
     f"ROC AUC, Stacking. Melhor técnica isolada: LightGBM, {fmt(K('lightgbm', 'Kaggle público'), 5)} "
     f"(privada {fmt(K('lightgbm', 'Kaggle privado'), 5)})."],
], columns=["Campo", "Preenchimento"]), "Identificação do trabalho.", col_widths=[4, 12.5], font=9.5)

# ================================================================ Resumo
rep.h("Resumo", 1)
rep.p(f"Este trabalho prevê a probabilidade de um cliente encerrar a conta bancária (churn) no desafio Playground "
      f"Series S4E1 do Kaggle, cuja métrica oficial é a área sob a curva ROC (AUC). A base tem "
      f"{eda['n_train']:_} clientes de treino, sem valores ausentes, e {pct(eda['churn_rate'])} de churn. A análise "
      f"exploratória revelou efeitos não lineares fortes: a idade tem relação em U invertido com o churn, e o número de "
      f"produtos tem relação não monotônica. Comparamos três técnicas distintas: regressão logística com splines "
      f"(modelo linear), LightGBM (ensemble de árvores por gradient boosting) e um perceptron multicamadas (rede neural). "
      f"Também avaliamos um stacking das três. Todas seguiram o mesmo protocolo: holdout estratificado de 20%, validação "
      f"cruzada estratificada de 5 folds no restante, semente fixa e baseline de referência. O LightGBM foi a melhor "
      f"técnica isolada, com AUC de validação de {fmt(gb['cv_val_auc'])} ± {fmt(gb['cv_val_auc_std'])} e "
      f"{fmt(K('lightgbm', 'Kaggle público'), 5)} (público) e {fmt(K('lightgbm', 'Kaggle privado'), 5)} (privado) no Kaggle. "
      f"Em seguida vieram a rede neural ({fmt(mlp['cv_val_auc'])}) e a regressão logística ({fmt(lr['cv_val_auc'])}), todas "
      f"muito acima do baseline baseado só na idade ({fmt(base)}). O stacking empatou com o LightGBM, porque as predições "
      f"dos modelos são muito correlacionadas. A ordem das técnicas foi idêntica na validação cruzada, no holdout e nos "
      f"dois placares do Kaggle. A principal conclusão é que, neste problema, capturar interações e fronteiras abruptas "
      f"entre atributos vale mais do que a capacidade de representação de uma rede neural.".replace("_", "."))
rep.p("**Palavras-chave:** churn bancário; classificação binária; gradient boosting; redes neurais; validação cruzada.",
      align_justify=False)

# ================================================================ 1 Introdução
rep.h("1 Introdução", 1)
rep.p("Conquistar um cliente novo costuma custar mais do que manter um atual. Por isso, bancos usam modelos de churn "
      "para identificar correntistas com risco de saída e direcionar ações de retenção, como contato, oferta de "
      "produtos ou revisão de tarifas. O desafio Playground Series S4E1 do Kaggle reproduz esse cenário com dados "
      "sintéticos, gerados por um modelo treinado sobre a base pública Bank Customer Churn Prediction. As "
      "distribuições são parecidas com as reais, mas não idênticas.")
rep.p("A tarefa é de **classificação binária**: a variável-alvo é Exited (1 = o cliente encerrou a conta; 0 = permaneceu), "
      "e a submissão traz, para cada cliente do teste, a probabilidade prevista de Exited = 1. A **métrica oficial é a área "
      "sob a curva ROC (AUC)**. A curva ROC traça a taxa de verdadeiros positivos, TPR = VP/(VP+FN), contra a taxa de "
      "falsos positivos, FPR = FP/(FP+VN), para todos os limiares possíveis. A AUC é a área sob essa curva e equivale à "
      "probabilidade de um cliente que saiu, sorteado ao acaso, receber escore maior que um cliente que ficou, também "
      "sorteado ao acaso: AUC = P(ŝ(x⁺) > ŝ(x⁻)). O valor 1 indica ordenação perfeita; 0,5 corresponde a um sorteio "
      "aleatório. A AUC avalia a ordenação por risco e não depende de limiar de decisão nem da proporção de classes. Por "
      "isso, todos os modelos produzem probabilidades, e a mesma métrica é usada em todas as etapas.")
rep.p("O objetivo é comparar três técnicas de aprendizado supervisionado de famílias distintas (um modelo linear, um "
      "ensemble de árvores e uma rede neural) sob o mesmo protocolo, e explicar as diferenças de desempenho a partir "
      "das características dos dados. **Organização:** a Seção 2 descreve os dados e a análise exploratória; a Seção 3, "
      "a preparação; a Seção 4, o protocolo experimental; a Seção 5 detalha cada tentativa; a Seção 6 compara e discute "
      "os resultados; e a Seção 7 conclui. Os apêndices trazem os comprovantes de submissão, a estrutura do código, "
      "as contribuições da dupla e material complementar.")

# ================================================================ 2 Dados e EDA
rep.h("2 Dados e análise exploratória", 1)
rep.p(f"O desafio fornece train.csv ({eda['n_train']:_} linhas, 14 colunas, incluindo o alvo), test.csv "
      f"({eda['n_test']:_} linhas, sem o alvo) e sample_submission.csv. Há 13 atributos além do alvo. A {T('dicionario')} "
      f"traz o dicionário de atributos. **Não há valores ausentes** em nenhum atributo, nem no treino nem no teste "
      f"(coluna Ausentes), nem linhas duplicadas, desconsiderando o id. Toda a análise da relação com o alvo usa somente "
      f"o arquivo de treino.".replace("_", "."))
dic = [
    ["id", "identificador", "Índice da linha", f"Único por linha; AUC univariada de {fmt(AU['id'], 2)}. Descartado."],
    ["CustomerId", "identificador", "Código do cliente", f"{eda['customerid_unique']:_} valores distintos; AUC de "
     f"{fmt(AU['CustomerId'], 2)}. Descartado.".replace("_", ".")],
    ["Surname", "categórico (texto)", "Sobrenome do cliente", f"Alta cardinalidade: {eda['surname_unique']:_} valores; "
     f"o mais frequente aparece {eda['surname_top_freq']:_} vezes.".replace("_", ".")],
    ["CreditScore", "numérico", "Pontuação de crédito", f"De {desc.loc['CreditScore', 'min']:.0f} a "
     f"{desc.loc['CreditScore', 'max']:.0f}; aproximadamente simétrico; pouco informativo (AUC de {fmt(AU['CreditScore'], 2)})."],
    ["Geography", "categórico", "País (France, Germany, Spain)", f"57% França; churn de {pct(rate('Geography', 'Germany'), 0)} na Alemanha."],
    ["Gender", "categórico", "Sexo", "Binário (Male/Female)."],
    ["Age", "numérico", "Idade (anos)", f"Média de {fmt(desc.loc['Age', 'mean'], 1)} e mediana de "
     f"{desc.loc['Age', '50%']:.0f}; assimetria à direita (máximo de {desc.loc['Age', 'max']:.0f}). Atributo mais forte."],
    ["Tenure", "numérico discreto", "Anos de relacionamento (0 a 10)", f"Aproximadamente uniforme; AUC de {fmt(AU['Tenure'], 2)}."],
    ["Balance", "numérico", "Saldo em conta", f"{pct(eda['balance_zero_frac'], 0)} de zeros, o que torna a distribuição bimodal."],
    ["NumOfProducts", "numérico discreto", "Número de produtos (1 a 4)", "Relação não monotônica com o alvo; 3 e 4 são raros."],
    ["HasCrCard", "binário", "Possui cartão de crédito", f"AUC de {fmt(AU['HasCrCard'], 2)}."],
    ["IsActiveMember", "binário", "Cliente ativo", "Metade dos clientes."],
    ["EstimatedSalary", "numérico", "Salário estimado", f"Aproximadamente uniforme; AUC de {fmt(AU['EstimatedSalary'], 2)}."],
    ["Exited", "binário (alvo)", "1 = encerrou a conta", f"{pct(eda['churn_rate'])} de positivos (desbalanceamento moderado)."],
]
dic = [[a, b, c, "0", e] for a, b, c, e in dic]
table("dicionario", pd.DataFrame(dic, columns=["Atributo", "Tipo", "Descrição", "Ausentes (%)", "Observações"]),
      "Dicionário de atributos (ausentes no treino e no teste; AUC = poder discriminativo do atributo isolado).",
      col_widths=[2.6, 2.4, 3.4, 1.4, 6.7], font=8)

rep.p(f"**Distribuições e desbalanceamento.** O alvo tem {pct(eda['churn_rate'])} de positivos ({F('eda_alvo')}), um "
      f"desbalanceamento moderado. A {F('eda_numericas')} mostra que Age é o atributo que mais separa as classes: os "
      f"clientes que saem concentram-se entre 40 e 60 anos. Balance tem uma grande massa em zero, e CreditScore, "
      f"EstimatedSalary e Tenure têm distribuições quase iguais nas duas classes. Não há outliers implausíveis: os "
      f"extremos (idade de 92 anos, saldo de 250 mil) são valores possíveis.")
fig("eda_alvo", FIG / "eda_alvo.png", f"Distribuição da variável-alvo Exited no treino ({pct(eda['churn_rate'])} de churn).", 5.5)
fig("eda_numericas", FIG / "eda_numericas.png", "Distribuições dos atributos numéricos por classe (histogramas normalizados). "
    "Age separa bem as classes; Balance tem massa em zero; CreditScore e EstimatedSalary quase se sobrepõem.")
rep.p(f"**Relação com o alvo.** As taxas de churn por categoria ({F('eda_categoricas')}) e por faixa de idade "
      f"({F('eda_idade_saldo')}) revelam efeitos que um modelo linear simples não captura. A {T('achados')} resume os "
      f"achados e as decisões que eles motivaram nas Seções 3 e 4. A correlação de Spearman entre os atributos "
      f"numéricos é baixa ({F('eda_corr')}, no Apêndice D), o que indica pouca redundância entre eles.")
fig("eda_categoricas", FIG / "eda_categoricas.png", "Taxa de churn por atributo categórico (a linha tracejada é a média "
    "geral; n = número de clientes). Destaques: 3 ou 4 produtos (88%), Alemanha (38%) e clientes inativos (30%).")
fig("eda_idade_saldo", FIG / "eda_idade_saldo.png", "Taxa de churn por faixa de idade, em forma de U invertido "
    "(esquerda), e por saldo zerado (direita).", 13)
achados = [
    ["A1. Idade com efeito não linear", f"Churn de {pct(age['mean'].iloc[1], 0)} (25 a 30 anos), "
     f"{pct(age_peak['mean'], 0)} ({age_peak.iloc[0]}) e {pct(age['mean'].iloc[-1], 0)} (acima de 70); AUC isolada de "
     f"{fmt(AU['Age'], 3)}.", "Splines cúbicas na regressão logística (Seção 3); justifica testar modelos não lineares."],
    ["A2. NumOfProducts não monotônico", f"1 produto: {pct(rate('NumOfProducts', 1), 0)}; 2: {pct(rate('NumOfProducts', 2), 0)}; "
     f"3: {pct(rate('NumOfProducts', 3), 0)}; 4: {pct(rate('NumOfProducts', 4), 0)}.", "Tratar como categoria (one-hot), não como número."],
    ["A3. Saldo zerado", f"{pct(eda['balance_zero_frac'], 0)} dos clientes; churn de {pct(eda['churn_balance_zero'], 0)} "
     f"(saldo zero) contra {pct(eda['churn_balance_pos'], 0)} (saldo positivo).", "Indicador binário BalanceZero."],
    ["A4. Identificadores e Surname", f"id e CustomerId sem sinal; Surname com {eda['surname_unique']:_} categorias, "
     f"das quais só {pct(eda['surname_test_unseen_frac'], 2)} não aparecem no treino.".replace("_", "."),
     "Descartar id e CustomerId; target encoding com cross-fitting em Surname."],
    ["A5. Desbalanceamento; treino e teste semelhantes", f"{pct(eda['churn_rate'])} de churn; estatística KS treino × teste "
     f"de no máximo {fmt(eda['max_ks_train_test'], 4)}.", "Divisões estratificadas; AUC sem reamostragem; esperar boa "
     "concordância entre validação e Kaggle."],
]
table("achados", pd.DataFrame(achados, columns=["Achado", "Evidência (treino)", "Decisão decorrente"]),
      "Achados da EDA e decisões de preparação e modelagem que eles motivaram.", col_widths=[3.6, 7, 5.9], font=8)

# ================================================================ 3 Preparação
rep.h("3 Preparação dos dados", 1)
item("Tratamento de ausentes.", "Não foi necessário: nenhum atributo tem valores ausentes no treino nem no teste "
     f"({T('dicionario')}). Por isso, não há imputação no pipeline.")
item("Codificação de categóricos.", "Geography, Gender e NumOfProducts (A2) recebem one-hot na regressão logística e na "
     "MLP; no LightGBM, viram códigos ordinais, já que árvores dividem por limiares e não precisam de variáveis "
     "indicadoras. Surname, de alta cardinalidade (A4), usa o TargetEncoder do scikit-learn, que substitui cada "
     "sobrenome pela taxa média de churn suavizada. Ele usa cross-fitting interno de 5 partes: em fit_transform, a "
     "codificação de cada linha de treino é calculada sem o alvo dessa linha.")
item("Escala e transformações.", "A regressão logística e a MLP recebem os numéricos padronizados (média 0, desvio 1), "
     "porque a regularização L2 e o gradiente descendente são sensíveis à escala. Na regressão logística, a busca de "
     "hiperparâmetros pode ainda expandir cada numérico em splines cúbicas (A1). O LightGBM recebe os numéricos sem "
     "transformação, porque árvores são invariantes a transformações monotônicas.")
item("Engenharia de atributos.", "Criamos BalanceZero (A3) e passamos a tratar NumOfProducts como categoria (A2). "
     "Removemos id e CustomerId (A4).")
item("Desbalanceamento.", f"Não aplicamos reamostragem nem class_weight. Com {pct(eda['churn_rate'])} de positivos, o "
     "desbalanceamento é moderado, e a AUC avalia a ordenação, que não muda com a reponderação das classes. Usamos "
     "estratificação em todas as divisões, e o limiar só é escolhido depois, para a matriz de confusão (Seção 4).")
item("Outliers.", "Nenhuma linha foi removida. Os extremos de Age e Balance são valores plausíveis e carregam sinal (A1). "
     "A regressão logística lida com a cauda pelas splines; as árvores são robustas a extremos.")
item("Prevenção de vazamento e ordem das operações.", "Primeiro separamos o holdout e os folds (Seção 4). Toda "
     "transformação que aprende com os dados (escala, splines, codificações) fica **dentro de um Pipeline do "
     "scikit-learn**, ajustado apenas nas linhas de treino de cada divisão. Os únicos atributos criados fora do "
     "pipeline (BalanceZero e NumOfProducts como texto) são calculados linha a linha e não usam informação de "
     f"outras linhas. A {T('prep')} resume a preparação que acompanha cada técnica.")
rep.p(f"**Vazamento detectado durante o desenvolvimento.** No primeiro diagnóstico da {F('lgbm_curva')}, o "
      "pré-processador foi ajustado com fit e depois aplicado com transform às mesmas linhas de treino. Desse jeito, "
      "o TargetEncoder não aplica o cross-fitting, e cada sobrenome passa a ser codificado com o próprio alvo da "
      "linha. A curva resultante era enganosa: a AUC de validação atingia o pico em cerca de 150 árvores e caía para "
      f"0,882. Com fit_transform, o pico passou para {peak_it} árvores ({fmt(curve.auc_val.max())}). As métricas "
      "oficiais não foram afetadas, porque são calculadas com o Pipeline completo, que chama fit_transform corretamente.")
prep = [
    ["Regressão Logística", "Splines cúbicas (5 ou 8 nós) + padronização", "One-hot", "TargetEncoder + padronização"],
    ["LightGBM", "Sem transformação", "Códigos ordinais", "TargetEncoder"],
    ["MLP", "Padronização", "One-hot", "TargetEncoder + padronização"],
]
table("prep", pd.DataFrame(prep, columns=["Técnica", "Numéricos", "Geography, Gender, NumOfProducts", "Surname"]),
      "Preparação específica de cada técnica (todas recebem também HasCrCard, IsActiveMember e BalanceZero sem alteração).",
      font=8.5)

# ================================================================ 4 Metodologia
rep.h("4 Metodologia experimental", 1)
item("Protocolo de validação.", "Usamos o mesmo protocolo para todas as técnicas, implementado em uma única função "
     "(src/evaluation.py), sempre com semente 42. (i) Primeiro separamos um **holdout estratificado de 20%** (33.007 "
     "clientes), nunca usado para escolher hiperparâmetros. (ii) Nos 80% restantes (dev, 132.027 clientes), rodamos "
     "**validação cruzada estratificada de 5 folds, com os mesmos folds para todas as técnicas**. Para a configuração "
     "escolhida, registramos a AUC média de treino e de validação dos folds e as predições out-of-fold (OOF). (iii) "
     "Treinamos a configuração escolhida em todo o dev e a avaliamos no holdout. (iv) Re-treinamos a mesma "
     "configuração em dev + holdout para prever o teste e gerar a submissão.")
item("Métricas.", "ROC AUC (oficial) em todas as etapas. Como complemento, reportamos no holdout a log loss, a matriz de "
     "confusão e a precisão, revocação e F1 por classe. O limiar de decisão maximiza a estatística de Youden (TPR − FPR) "
     "e é escolhido nas predições OOF, ou seja, sem olhar o holdout.")
item("Baselines.", f"(a) DummyClassifier com a prior, cuja AUC é 0,5 por construção. (b) Uma regra sem aprendizado que usa "
     f"a idade como escore (AUC de validação de {fmt(base)}). Toda técnica precisa superar (b) com folga. Isso também "
     f"confirma que o alvo está correto: com um alvo trocado, nenhum modelo superaria 0,5.")
item("Ajuste de hiperparâmetros.", "Feito dentro de cada tentativa, por busca em grade (GridSearchCV) ou busca aleatória "
     "(RandomizedSearchCV) sobre os 5 folds do dev, sempre com a AUC como critério. Os espaços de busca estão nas "
     f"Seções 5.1 a 5.3 e na {T('espaco_busca')} (Apêndice D). As buscas usam error_score='raise', para que uma "
     "configuração que falhe interrompa a execução em vez de ser descartada em silêncio. **O placar público do Kaggle "
     "não foi usado em nenhuma decisão:** cada técnica foi submetida uma única vez, depois de escolhida pela validação.")
item("Ambiente.", f"Execução local em CPU, sem GPU (a {T('ambiente')} traz os detalhes). O pipeline completo leva cerca "
     "de 10 minutos.")
table("ambiente", pd.DataFrame([
    ["Hardware", "AMD Ryzen 9 5900HS (8 núcleos/16 threads), 24 GB de RAM, sem GPU"],
    ["Sistema / linguagem", f"Windows 11; Python {platform.python_version()}"],
    ["Bibliotecas", f"scikit-learn {sklearn.__version__}; LightGBM {lightgbm.__version__}; pandas {pd.__version__}; "
     f"NumPy {numpy.__version__}; matplotlib e seaborn (gráficos); kaggle (API)"],
    ["Semente", "SEED = 42 na divisão, nos folds, nas buscas e nos modelos (src/config.py)"],
], columns=["Item", "Descrição"]), "Ambiente de execução.", col_widths=[3.5, 13], font=8.5)


def res_table(key, n, label):
    r = R[n]
    ft = r.get("fit_time_dev_s")
    table(key, pd.DataFrame([[fmt(r["cv_train_auc"]), f"{fmt(r['cv_val_auc'])} ± {fmt(r['cv_val_auc_std'])}",
                              fmt(r["holdout_auc"]), fmt(K(n, "Kaggle público"), 5), fmt(K(n, "Kaggle privado"), 5),
                              fmt(ft, 1) if ft is not None else "soma das bases"]],
                            columns=["Treino (CV)", "Validação (CV)", "Holdout", "Kaggle público", "Kaggle privado",
                                     "Tempo de treino (s)"]),
          f"Resultados da tentativa {label} (ROC AUC; tempo de um ajuste no dev).", font=8.5)


# ================================================================ 5 Tentativas
rep.h("5 Tentativas", 1)
rep.p(f"**Baselines.** O Dummy obteve AUC de 0,5 em todas as etapas. A regra da idade obteve {fmt(bi['cv_val_auc'])} na "
      f"validação, {fmt(bi['holdout_auc'])} no holdout e {fmt(K('baseline_idade', 'Kaggle público'), 5)} / "
      f"{fmt(K('baseline_idade', 'Kaggle privado'), 5)} no Kaggle (público / privado). Esse é o patamar a superar: um "
      f"modelo abaixo de 0,75 não aproveita os demais atributos.")

# ---- 5.1
rep.h("5.1 Tentativa 1: Regressão Logística (LogisticRegression)", 2)
item("Descrição.", "Modelo linear generalizado que estima P(y = 1 | x) = σ(wᵀφ(x) + b), em que σ é a função logística. "
     "Os pesos minimizam a log loss com penalidade L2: Σ −[y log p + (1−y) log(1−p)] + ‖w‖²/(2C). Aqui, φ(x) é a "
     "representação dos atributos, que pode incluir splines cúbicas (combinações de polinômios por partes que dão "
     "curvatura ao efeito de cada atributo, mantendo o modelo linear nos parâmetros).")
item("Justificativa.", "É o modelo de referência para classificação binária: rápido, estável e com coeficientes "
     "interpretáveis, o que importa em um contexto bancário. A EDA (A1, A2) indicou não linearidades, por isso a "
     "representação com splines entrou como hiperparâmetro.")
item("Configuração.", f"GridSearchCV com 15 combinações: representação dos numéricos ∈ {{padronização, splines com 5 nós, "
     f"splines com 8 nós}} × C ∈ {{0,001; 0,01; 0,1; 1; 10}}. Escolhido: **splines com 8 nós e C = "
     f"{lr['best_params']['clf__C']:g}**.")
item("Resultados.", f"Estão na {T('res_logreg')}. O tempo da busca completa foi de {fmt(lr['tuning_time_s'], 0)} s.")
res_table("res_logreg", "logreg", "1 (Regressão Logística)")
item("Análise.", f"Trocar a padronização por splines elevou a AUC de validação de {fmt(lr_by_rep['padronização'])} para "
     f"{fmt(lr_by_rep['splines (8 nós)'])} (+{fmt(gain_spline)}), o que confirma o achado A1. Com C ≥ 0,1, o resultado "
     f"praticamente não muda: com 132 mil linhas e cerca de 50 colunas, há pouca variância a controlar "
     f"({T('grade_lr')}, Apêndice D). O gap entre treino e validação é pequeno "
     f"({fmt(lr['cv_train_auc'] - lr['cv_val_auc'])}), o que indica **subajuste por viés**, e não sobreajuste: o modelo "
     f"não representa interações. Os coeficientes ({F('logreg_coef')}) reproduzem a EDA: 3 produtos "
     f"(+{fmt(coef['NumOfProducts_3'], 2)} na log-chance), 4 produtos e Alemanha aumentam o risco; 2 produtos "
     f"({fmt(coef['NumOfProducts_2'], 2)}), ser membro ativo e ser homem reduzem. No holdout ({F('roc_logreg')}), com o "
     f"limiar de Youden, a revocação de churn foi de {fmt(cr('logreg').loc['Saiu (1)', 'recall'], 3)} e a precisão, de "
     f"{fmt(cr('logreg').loc['Saiu (1)', 'precision'], 3)}. Os falsos positivos são o erro mais frequente: clientes "
     f"que o modelo marca como de risco, mas que permanecem.")
item("Vantagens e limitações neste problema.", "É o modelo mais barato e o único com efeitos diretamente legíveis. "
     "Por outro lado, exigiu engenharia manual (splines, NumOfProducts como categoria) para chegar perto dos outros, "
     "e ainda assim não capta interações como idade × número de produtos. Sem as splines, ficaria 0,009 mais baixo.")
item("Correspondência com o código.", "sklearn.linear_model.LogisticRegression (scripts/s03_logreg.py), com o solver "
     "padrão lbfgs, penalidade L2 padrão, max_iter=3000 e random_state=42. Usa SplineTransformer(degree=3, n_knots=8, "
     "nós uniformes por padrão), StandardScaler, OneHotEncoder(drop='if_binary') e TargetEncoder(cv=5 e suavização "
     "'auto', ambos padrão; random_state=42).")
fig("logreg_coef", FIG / "logreg_coeficientes.png", "Regressão Logística: os 20 maiores coeficientes em módulo "
    "(atributos padronizados; positivo = aumenta a chance de churn). Age_sp_k são as bases da spline da idade.", 8.5)
fig("roc_logreg", FIG / "roc_cm_logreg.png", f"Regressão Logística no holdout: curva ROC e matriz de confusão "
    f"(limiar de Youden = {fmt(lr['threshold_youden_oof'], 3)}).", 12)

# ---- 5.2
rep.h("5.2 Tentativa 2: LightGBM (LGBMClassifier, gradient boosting de árvores)", 2)
bp = gb["best_params"]
item("Descrição.", "Gradient boosting: o modelo é uma soma de árvores de regressão, F(x) = Σₘ η·fₘ(x), em que cada "
     "árvore fₘ é ajustada ao gradiente negativo da log loss em relação às predições da soma anterior, e η é a taxa "
     "de aprendizado. O LightGBM cresce as árvores folha a folha (escolhendo a divisão de maior ganho) e usa "
     "histogramas para acelerar a busca de limiares.")
item("Justificativa.", "Árvores capturam não linearidades (A1), categorias não monotônicas (A2) e interações sem "
     "engenharia manual. Gradient boosting costuma ser o estado da arte em dados tabulares desse porte.")
item("Configuração.", f"RandomizedSearchCV com 30 configurações sobre n_estimators, learning_rate, num_leaves, "
     f"min_child_samples, subsample, colsample_bytree e reg_lambda ({T('espaco_busca')}). Escolhido: "
     f"**{bp['clf__n_estimators']} árvores, learning_rate = {bp['clf__learning_rate']}, num_leaves = "
     f"{bp['clf__num_leaves']}, min_child_samples = {bp['clf__min_child_samples']}, subsample = {bp['clf__subsample']}, "
     f"colsample_bytree = {bp['clf__colsample_bytree']} e reg_lambda = {bp['clf__reg_lambda']}**.")
item("Resultados.", f"Estão na {T('res_lgbm')}. O tempo da busca completa foi de {fmt(gb['tuning_time_s'], 0)} s.")
res_table("res_lgbm", "lightgbm", "2 (LightGBM)")
item("Análise.", f"A busca preferiu muitas árvores pequenas ({bp['clf__num_leaves']} folhas), com taxa de aprendizado "
     f"baixa e subamostragem de linhas: um regime bem regularizado. O gap entre treino e validação "
     f"({fmt(gb['cv_train_auc'] - gb['cv_val_auc'])}) é o maior das três técnicas, como se espera de um modelo mais "
     f"flexível. Mesmo assim, a {F('lgbm_curva')} mostra que a AUC de validação **não cai** com o aumento do número de "
     f"árvores: ela se estabiliza perto da quantidade escolhida (pico em {peak_it}), enquanto a de treino continua "
     f"subindo. Ou seja, o gap ainda não custa generalização. Na importância por ganho ({F('lgbm_imp')}), Age "
     f"({pct(imp['Age'], 0)}) e NumOfProducts ({pct(imp['NumOfProducts'], 0)}) somam quase 70%, seguidos de "
     f"IsActiveMember, Balance e Geography: a mesma ordem da AUC univariada da EDA. Já BalanceZero tem importância "
     f"praticamente nula, porque as árvores obtêm a mesma informação dividindo Balance em zero. No holdout "
     f"({F('roc_lgbm')}), a revocação de churn foi de {fmt(cr('lightgbm').loc['Saiu (1)', 'recall'], 3)} e a precisão, "
     f"de {fmt(cr('lightgbm').loc['Saiu (1)', 'precision'], 3)}.")
item("Vantagens e limitações neste problema.", f"Teve o melhor desempenho com preparação mínima e treina em "
     f"{fmt(gb['fit_time_dev_s'], 1)} s. É, porém, a técnica mais sensível a hiperparâmetros: a AUC de validação variou "
     f"de {fmt(tun_gb.mean_test_score.min())} a {fmt(tun_gb.mean_test_score.max())} entre as configurações da busca. A "
     f"interpretação se limita a importâncias globais, sem o sinal do efeito.")
item("Correspondência com o código.", "lightgbm.LGBMClassifier (scripts/s04_lightgbm.py), com boosting_type='gbdt', "
     "objective binário e max_depth=−1 (sem limite), todos padrão; subsample_freq=1, random_state=42 e n_jobs=4. "
     "Usa OrdinalEncoder e TargetEncoder.")
fig("lgbm_imp", FIG / "lightgbm_importancia.png", "LightGBM: importância dos atributos por ganho (fração do ganho total).", 8)
fig("lgbm_curva", FIG / "lightgbm_curva_iteracoes.png", "LightGBM: AUC de treino e de validação a cada árvore adicionada, "
    "no fold 1 (escore; maior = melhor). A linha tracejada marca o número de árvores escolhido pela validação cruzada.", 10)
fig("roc_lgbm", FIG / "roc_cm_lightgbm.png", f"LightGBM no holdout: curva ROC e matriz de confusão "
    f"(limiar de Youden = {fmt(gb['threshold_youden_oof'], 3)}).", 12)

# ---- 5.3
rep.h("5.3 Tentativa 3: Rede neural (perceptron multicamadas, MLPClassifier)", 2)
bp = mlp["best_params"]
item("Descrição.", "Rede totalmente conectada: cada camada oculta calcula h = ReLU(Wh₋₁ + b), e a saída é "
     "p = σ(wᵀh + b). Os pesos minimizam a log loss com penalidade L2 (alpha), por retropropagação e com o otimizador "
     "Adam em mini-lotes.")
item("Justificativa.", "Redes neurais aproximam funções não lineares e interações arbitrárias, e são a terceira família "
     "clássica de aprendizado supervisionado. Testar a MLP mostra se a capacidade de representação compensa a ausência "
     "do viés indutivo das árvores.")
item("Configuração.", f"RandomizedSearchCV com 12 configurações: camadas ∈ {{(32), (64), (64, 32), (128, 64), "
     f"(128, 64, 32)}}, alpha ∈ {{1e−5, 1e−4, 1e−3, 1e−2}}, taxa de aprendizado ∈ {{3e−4, 1e−3, 3e−3}} e tamanho de lote "
     f"∈ {{256, 512, 1024}}. Escolhido: **camadas {bp['clf__hidden_layer_sizes']}, alpha = {bp['clf__alpha']}, taxa de "
     f"aprendizado = {bp['clf__learning_rate_init']} e lote = {bp['clf__batch_size']}**. O treino é feito época a época, "
     f"com **early stopping pela log loss** de uma validação interna de 10%, separada do treino recebido (paciência de "
     f"10 épocas, mantendo os pesos da melhor época). Implementamos esse controle porque o early stopping nativo do "
     f"MLPClassifier monitora a acurácia. Com 21% de churn, a acurácia quase não varia, e em testes preliminares o "
     f"treino parava já na 1ª época.")
item("Resultados.", f"Estão na {T('res_mlp')}. O tempo da busca completa foi de {fmt(mlp['tuning_time_s'], 0)} s.")
res_table("res_mlp", "mlp", "3 (MLP)")
item("Análise.", f"Na {F('mlp_curvas')}, a perda de treino continua caindo, enquanto a perda de validação se estabiliza "
     f"por volta da 15ª época. A AUC de validação acompanha esse comportamento: na melhor época ({best_ep} de "
     f"{mlp['n_epochs']}), foi de {fmt(mlp_at_best['auc_validacao'])}, contra {fmt(mlp_at_best['auc_treino'])} no treino. "
     f"O early stopping contém o sobreajuste, e o gap na validação cruzada ficou em "
     f"{fmt(mlp['cv_train_auc'] - mlp['cv_val_auc'])}. A busca foi notavelmente **plana**: as 12 configurações ficaram "
     f"entre {fmt(tun_mlp.mean_test_score.min())} e {fmt(tun_mlp.mean_test_score.max())}. Com early stopping, nem a "
     f"capacidade da rede nem a regularização são o fator limitante. A rede chega a um patamar cerca de 0,0025 abaixo "
     f"do LightGBM, independentemente da arquitetura. No holdout ({F('roc_mlp')}), a MLP teve a maior precisão de "
     f"churn ({fmt(cr('mlp').loc['Saiu (1)', 'precision'], 3)}), mas a menor revocação "
     f"({fmt(cr('mlp').loc['Saiu (1)', 'recall'], 3)}).")
item("Vantagens e limitações neste problema.", f"É robusta à escolha de hiperparâmetros e superou o modelo linear sem "
     f"engenharia manual de splines. Por outro lado, é a técnica mais cara por ajuste ({fmt(mlp['fit_time_dev_s'], 0)} s), "
     f"exige padronização e um critério de parada adequado ao desbalanceamento, e não é interpretável.")
item("Correspondência com o código.", "EarlyStoppingMLP (src/models.py), que encapsula o "
     "sklearn.neural_network.MLPClassifier treinado com partial_fit (uma época por chamada); scripts/s05_mlp.py. "
     "Parâmetros padrão relevantes: activation='relu', solver='adam' e learning_rate='constant'. Definidos por nós: "
     "max_epochs=150, patience=10, validation_fraction=0.1 e random_state=42. Usa StandardScaler, OneHotEncoder e "
     "TargetEncoder.")
fig("mlp_curvas", FIG / "mlp_curvas_perda.png", "MLP escolhida: log loss (erro; menor = melhor, à esquerda) e AUC "
    "(escore; maior = melhor, à direita) por época, no treino e na validação interna. A linha tracejada marca a época "
    "cujos pesos foram mantidos.", 15)
fig("roc_mlp", FIG / "roc_cm_mlp.png", f"MLP no holdout: curva ROC e matriz de confusão "
    f"(limiar de Youden = {fmt(mlp['threshold_youden_oof'], 3)}).", 12)

# ---- 5.4
rep.h("5.4 Tentativa extra: Stacking das três técnicas", 2)
mc = st["meta_coef"]
item("Descrição e configuração.", "Uma regressão logística (meta-modelo, C = 1) recebe o logit das predições OOF das "
     "três técnicas e aprende como combiná-las. Como a predição OOF de cada linha vem de um modelo que não a viu no "
     "treino, o meta-modelo não aprende com predições otimistas. No teste, o meta-modelo é aplicado às predições dos "
     "três modelos re-treinados em dev + holdout. Implementação manual (scripts/s06_stacking.py), com "
     "sklearn.linear_model.LogisticRegression como meta-modelo.")
item("Resultados.", f"Estão na {T('res_stack')}.")
res_table("res_stack", "stacking", "extra (Stacking)")
item("Análise.", f"Os pesos aprendidos foram LightGBM = {fmt(mc['lightgbm'], 2)}, MLP = {fmt(mc['mlp'], 2)} e Regressão "
     f"Logística = {fmt(mc['logreg'], 2)}: o meta-modelo praticamente descartou o modelo linear. O ganho sobre o "
     f"LightGBM sozinho foi inferior a 0,0002 na validação e no holdout, e a média simples das três probabilidades "
     f"chegou a piorar o holdout ({fmt(st['holdout_auc_media_simples'])}). O motivo é a baixa diversidade: a correlação "
     f"de Spearman entre as predições OOF é de {fmt(corr.loc['lightgbm', 'mlp'], 3)} entre LightGBM e MLP e de "
     f"{fmt(corr.loc['logreg', 'lightgbm'], 3)} entre LightGBM e Regressão Logística. Os modelos erram nos mesmos "
     f"clientes, então combiná-los não acrescenta informação ({F('roc_stack')}, no Apêndice D).")

# ================================================================ 6 Comparação
rep.h("6 Comparação e discussão", 1)
rows = []
for n, lab in [("baseline_dummy", "Baseline: Dummy (prior)"), ("baseline_idade", "Baseline: regra da idade"),
               ("logreg", "Tentativa 1: Regressão Logística"), ("lightgbm", "Tentativa 2: LightGBM"),
               ("mlp", "Tentativa 3: MLP"), ("stacking", "Extra: Stacking")]:
    r = R[n]
    ft = r.get("fit_time_dev_s")
    rows.append([lab, fmt(r["cv_train_auc"]), f"{fmt(r['cv_val_auc'])} ± {fmt(r['cv_val_auc_std'])}",
                 fmt(r["holdout_auc"]), fmt(K(n, "Kaggle público"), 5), fmt(K(n, "Kaggle privado"), 5),
                 fmt(ft, 1) if ft is not None else "soma das bases",
                 "–" if n.startswith("baseline") else f"+{fmt(100 * (r['cv_val_auc'] - base) / base, 1)}%", sub_date])
table("comparacao", pd.DataFrame(rows, columns=["Técnica", "Treino", "Validação (média ± dp)", "Holdout", "Kaggle público",
                                                "Kaggle privado", "Tempo de treino (s)", "Δ validação vs. idade",
                                                "Data da submissão"]),
      "Comparação entre as técnicas (métrica: ROC AUC). Treino e validação: média dos 5 folds com a configuração escolhida; "
      "dp: desvio-padrão entre os folds. Tempo de treino: um ajuste no dev. Δ: diferença percentual da AUC de validação "
      "em relação ao baseline da idade.", col_widths=[3.4, 1.4, 2.4, 1.4, 1.6, 1.6, 1.5, 1.6, 1.8], font=7.5)
rep.p(f"A {T('comparacao')}, a {F('comp_zoom')} e a {F('comp_box')} resumem os resultados (as curvas ROC de "
      f"todas as técnicas estão na {F('comp_roc')}, no Apêndice D). **O LightGBM foi a melhor técnica isolada em todas as etapas.** A diferença para a MLP "
      f"({fmt(gb['cv_val_auc'] - mlp['cv_val_auc'])}) e para a Regressão Logística "
      f"({fmt(gb['cv_val_auc'] - lr['cv_val_auc'])}) é maior que o desvio-padrão entre folds (cerca de 0,002), e a "
      f"ordem LightGBM > MLP > Regressão Logística se repetiu **em todos os 5 folds** ({F('comp_box')} e "
      f"{F('comp_folds')}). Como os folds são os mesmos para todas as técnicas, a comparação é pareada, e a diferença "
      f"não é fruto de ruído. Entre o stacking e o LightGBM, por outro lado, a diferença é de apenas 0,0001, bem dentro "
      f"da variabilidade: na prática, um empate.")
fig("comp_zoom", FIG / "comparacao_zoom.png", "AUC de treino, validação (com desvio-padrão entre folds), holdout e Kaggle "
    f"por técnica (eixo y ampliado; maior = melhor). Os baselines aparecem na {F('comp_barras')} (Apêndice D).", 14.5)
fig("comp_box", FIG / "comparacao_boxplot_folds.png", "Distribuição da AUC de validação nos 5 folds por técnica "
    "(o triângulo indica a média).", 12)
rep.p("**Por que o LightGBM venceu (relação com a EDA).** O sinal está concentrado em poucas variáveis com efeitos não "
      "lineares (A1, A2) e em interações: o risco associado à idade muda conforme o número de produtos, a atividade "
      "do cliente e o país. As árvores representam essas regiões por divisões sucessivas, e a fronteira abrupta entre "
      "2 e 3 produtos é exatamente o tipo de padrão que um limiar de árvore captura. A Regressão Logística ganhou "
      "curvatura com as splines (+0,009), mas continua aditiva, sem interações: tem baixa variância e viés alto. A MLP "
      "pode, em princípio, aprender interações, mas produz funções suaves e precisa aprender do zero, a partir de "
      "entradas padronizadas, o que as árvores obtêm diretamente. Ela ficou no meio do caminho, de forma consistente "
      "com a literatura sobre dados tabulares (GRINSZTAJN; OYALLON; VAROQUAUX, 2022).")
rep.p(f"**Treino × validação × Kaggle.** O maior gap entre treino e validação é o do LightGBM "
      f"({fmt(gb['cv_train_auc'] - gb['cv_val_auc'])}), mas ele não se traduziu em perda no holdout nem no Kaggle. A "
      f"validação cruzada e o holdout concordaram em menos de 0,001 em todas as técnicas, como esperado, já que treino e "
      f"teste têm a mesma distribuição (A5). As notas do Kaggle ficaram cerca de 0,005 abaixo da validação no placar "
      f"público e cerca de 0,0015 abaixo no privado. A mesma defasagem aparece no baseline da idade (público "
      f"{fmt(K('baseline_idade', 'Kaggle público'), 4)} contra privado {fmt(K('baseline_idade', 'Kaggle privado'), 4)}), "
      f"que não tem parâmetros ajustados. Portanto, ela reflete a variação amostral da partição pública do teste, e não "
      f"sobreajuste dos modelos. Como o placar público não foi usado para nenhuma escolha, a nota privada é uma "
      f"estimativa honesta, e a ordem das técnicas se manteve nas cinco colunas de AUC da {T('comparacao')}.")
rep.p(f"**Custo versus ganho e interpretabilidade.** A {T('qualitativa')} resume o que observamos. A Regressão Logística "
      f"custa uma fração do tempo e perde cerca de 0,01 de AUC. Seria uma alternativa defensável se a explicabilidade "
      f"fosse requisito regulatório: o efeito de cada variável é lido diretamente na log-chance. O LightGBM oferece o "
      f"melhor equilíbrio: desempenho máximo, treino em segundos e importâncias de atributos. A MLP custou mais por "
      f"ajuste, rendeu menos que o LightGBM e é a menos interpretável. O stacking acrescenta complexidade sem ganho "
      f"relevante.")
qual = [
    ["Custo de treinamento (CPU)", f"Busca {fmt(lr['tuning_time_s'], 0)} s; ajuste {fmt(lr['fit_time_dev_s'], 1)} s",
     f"Busca {fmt(gb['tuning_time_s'], 0)} s; ajuste {fmt(gb['fit_time_dev_s'], 1)} s",
     f"Busca {fmt(mlp['tuning_time_s'], 0)} s; ajuste {fmt(mlp['fit_time_dev_s'], 0)} s (o maior)"],
    ["Interpretabilidade", f"Alta: coeficientes com sinal (ex.: 3 produtos, +{fmt(coef['NumOfProducts_3'], 1)} na log-chance)",
     "Média: importância global sem sinal; ordem coerente com a EDA", "Baixa: sem leitura direta dos pesos"],
    ["Sensibilidade a hiperparâmetros", f"Só a representação importa (+{fmt(gain_spline, 4)}); C ≥ 0,1 indiferente",
     f"A maior: {fmt(tun_gb.mean_test_score.min())} a {fmt(tun_gb.mean_test_score.max())} entre 30 configurações",
     f"Quase nula: {fmt(tun_mlp.mean_test_score.min())} a {fmt(tun_mlp.mean_test_score.max())} entre 12 configurações"],
    ["Preparação de dados exigida", "Alta: splines, one-hot, padronização", "Mínima: códigos ordinais",
     "Média: padronização, one-hot e early stopping próprio"],
    ["Comportamento observado", f"Subajuste (viés); gap de {fmt(lr['cv_train_auc'] - lr['cv_val_auc'])}",
     f"Gap de {fmt(gb['cv_train_auc'] - gb['cv_val_auc'])}, sem queda da validação com mais árvores",
     f"Validação estabiliza por volta da época 15; gap de {fmt(mlp['cv_train_auc'] - mlp['cv_val_auc'])}"],
]
table("qualitativa", pd.DataFrame(qual, columns=["Aspecto", "Tentativa 1: Regressão Logística", "Tentativa 2: LightGBM",
                                                 "Tentativa 3: MLP"]),
      "Comparação qualitativa entre as técnicas, com base no que observamos nos experimentos.",
      col_widths=[3.4, 4.4, 4.4, 4.4], font=8)
rep.p(f"**Desempenho operacional.** No holdout, com o limiar de Youden, as três técnicas identificam entre 78% e 80% "
      f"dos clientes que saem, com precisão de 54% a 56% ({T('por_classe')}): cerca de metade dos clientes sinalizados "
      f"realmente sai. Para uma ação de retenção barata, como um contato, esse equilíbrio é razoável. O limiar pode ser "
      f"deslocado conforme o custo de cada tipo de erro, sem alterar a AUC.")
crt = []
for n, lab in [("logreg", "Regressão Logística"), ("lightgbm", "LightGBM"), ("mlp", "MLP"), ("stacking", "Stacking")]:
    c = cr(n)
    crt.append([lab, fmt(c.loc["Saiu (1)", "precision"], 3), fmt(c.loc["Saiu (1)", "recall"], 3),
                fmt(c.loc["Saiu (1)", "f1-score"], 3), fmt(c.loc["Ficou (0)", "precision"], 3),
                fmt(c.loc["Ficou (0)", "recall"], 3), fmt(c.loc["Ficou (0)", "f1-score"], 3),
                fmt(c.loc["accuracy", "precision"], 3)])
table("por_classe", pd.DataFrame(crt, columns=["Técnica", "Precisão (saiu)", "Revocação (saiu)", "F1 (saiu)",
                                               "Precisão (ficou)", "Revocação (ficou)", "F1 (ficou)", "Acurácia"]),
      "Precisão, revocação e F1 por classe no holdout (limiar de Youden escolhido nas predições OOF).", font=8)

# ================================================================ 7 Conclusão
rep.h("7 Conclusão", 1)
rep.p(f"**Resposta ao objetivo.** Neste problema, o ensemble de árvores (LightGBM) foi a melhor técnica, com AUC de "
      f"validação de {fmt(gb['cv_val_auc'])} e {fmt(K('lightgbm', 'Kaggle privado'), 5)} no placar privado do Kaggle. "
      f"Em seguida vieram a rede neural ({fmt(mlp['cv_val_auc'])}) e a regressão logística ({fmt(lr['cv_val_auc'])}), "
      f"todas cerca de 18% acima do baseline da idade.")
rep.p("**O que aprendemos.** (i) A EDA explicou os resultados: as não linearidades de idade e número de produtos "
      "justificaram tanto o ganho das splines no modelo linear quanto a vantagem das árvores. (ii) Mais flexibilidade "
      "não garante mais desempenho: a MLP, apesar da capacidade de representação, ficou abaixo do boosting e foi "
      "insensível à arquitetura. (iii) Combinar modelos só ajuda quando eles erram em clientes diferentes, o que não "
      "foi o caso aqui. (iv) Detalhes de implementação mudam conclusões. O early stopping padrão por acurácia e uma "
      "busca que falhava em silêncio teriam subestimado a rede neural, e um uso incorreto do TargetEncoder produziu "
      "uma curva com vazamento. Validar cada etapa contra um baseline e com error_score='raise' foi essencial.")
rep.p("**Limitações.** Os dados são sintéticos, e não usamos a base original que os gerou. As buscas foram limitadas "
      "(30 e 12 configurações), por tempo de CPU. Executamos uma única semente, de modo que não medimos a variância "
      "devida à inicialização da MLP. E o limiar operacional foi escolhido por um critério estatístico (Youden), e não "
      "pelo custo real de retenção.")
rep.p("**Trabalhos futuros.** (i) Adicionar interações explícitas (ex.: Age × NumOfProducts, Geography × Balance) à "
      "regressão logística e medir quanto da diferença para as árvores elas recuperam. (ii) Otimização bayesiana dos "
      "hiperparâmetros do LightGBM e teste com CatBoost, que trata categorias nativamente. (iii) Repetir o protocolo "
      "com várias sementes para obter intervalos de confiança. (iv) Definir o limiar a partir de uma matriz de custos "
      "de retenção.")

# ================================================================ Referências
rep.h("Referências", 1)
for ref in [
    "FAWCETT, T. An introduction to ROC analysis. Pattern Recognition Letters, v. 27, n. 8, p. 861–874, 2006.",
    "GRINSZTAJN, L.; OYALLON, E.; VAROQUAUX, G. Why do tree-based models still outperform deep learning on typical "
    "tabular data? In: Advances in Neural Information Processing Systems 35 (Datasets and Benchmarks Track), 2022.",
    "HASTIE, T.; TIBSHIRANI, R.; FRIEDMAN, J. The elements of statistical learning. 2. ed. New York: Springer, 2009.",
    f"KAGGLE. Binary Classification with a Bank Churn Dataset: Playground Series, Season 4, Episode 1. Kaggle, 2024. "
    f"Disponível em: {DESAFIO}. Acesso em: 28 nov. 2026.",
    "KE, G. et al. LightGBM: a highly efficient gradient boosting decision tree. In: Advances in Neural Information "
    "Processing Systems 30, 2017. p. 3146–3154.",
    "KINGMA, D. P.; BA, J. Adam: a method for stochastic optimization. In: International Conference on Learning "
    "Representations (ICLR), 2015.",
    "MICCI-BARRECA, D. A preprocessing scheme for high-cardinality categorical attributes in classification and "
    "prediction problems. ACM SIGKDD Explorations Newsletter, v. 3, n. 1, p. 27–32, 2001.",
    "PEDREGOSA, F. et al. Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, v. 12, "
    "p. 2825–2830, 2011.",
    "SCIKIT-LEARN. Common pitfalls and recommended practices. Disponível em: "
    "https://scikit-learn.org/stable/common_pitfalls.html. Acesso em: 28 nov. 2026.",
    "WOLPERT, D. H. Stacked generalization. Neural Networks, v. 5, n. 2, p. 241–259, 1992.",
]:
    rep.p(ref, align_justify=False)

# ================================================================ Apêndices
rep.page_break()
rep.h("Apêndice A. Comprovantes de submissão", 1)
rep.p("Página My Submissions do desafio, na conta guirodolfo, com as seis submissões tardias, suas descrições e as "
      f"pontuações privada e pública ({F('kaggle_1')} e {F('kaggle_2')}). A {F('kaggle_3')} mostra a mesma página com o "
      f"menu da conta aberto, identificando o usuário logado. A {T('kaggle_api')} traz os mesmos dados, com "
      "data e hora, obtidos pela API do Kaggle (scripts/s07_kaggle.py).")
fig("kaggle_1", IMG / "kaggle_submissions_1.png", "Página My Submissions do desafio (conta guirodolfo), parte superior.", 16)
fig("kaggle_2", IMG / "kaggle_submissions_2.png", "Página My Submissions com as seis submissões e as pontuações "
    "privada e pública.", 16)
fig("kaggle_3", IMG / "kaggle_submissions_3.png", "Página My Submissions com o menu da conta aberto, mostrando o "
    "usuário logado (Guilherme, conta guirodolfo) e as seis submissões.", 16)
kk =ks[["arquivo", "descricao", "data", "public", "private"]].copy()
kk["data"] = kk["data"].map(lambda s: to_brt(s).strftime("%d/%m/%Y %H:%M"))
kk["public"] = kk["public"].map(lambda v: fmt(v, 5)); kk["private"] = kk["private"].map(lambda v: fmt(v, 5))
kk.columns = ["Arquivo", "Descrição", "Data (horário de Brasília)", "Público", "Privado"]
table("kaggle_api", kk, "Submissões registradas via API do Kaggle (conta guirodolfo).", font=8)

rep.h("Apêndice B. Estrutura do código", 1)
rep.p(f"Repositório: {GITHUB}. Os dados não estão no repositório: baixe train.csv e test.csv na aba Data do desafio "
      "(ou use scripts/s00_download.py com o token da API) e coloque-os em data/. Instalação: pip install -r "
      "requirements.txt (Python 3.11). Ordem de execução: python run_all.py (s00 a s06 e s08); depois "
      "python -m scripts.s07_kaggle submit e scores, python -m scripts.s08_compare e python -m scripts.s09_report. "
      f"A {T('codigo')} descreve cada arquivo.")
codigo = [
    ["src/config.py", "Caminhos, semente (42), protocolo (5 folds, holdout de 20%), grupos de atributos"],
    ["src/data.py", "Leitura, atributos linha a linha, holdout estratificado e folds fixos"],
    ["src/features.py", "Pré-processadores (ColumnTransformer) de cada técnica"],
    ["src/evaluation.py", "Rotina única de avaliação: busca, CV, holdout, re-treino, submissão, figuras ROC e matriz de confusão"],
    ["src/models.py", "EarlyStoppingMLP: MLPClassifier com early stopping pela log loss"],
    ["src/docx_helpers.py", "Funções auxiliares para gerar o relatório"],
    ["scripts/s00_download.py", "Download dos dados via API do Kaggle"],
    ["scripts/s01_eda.py", "Análise exploratória (figuras eda_* e tabelas eda_*)"],
    ["scripts/s02_baseline.py", "Baselines Dummy e regra da idade"],
    ["scripts/s03_logreg.py, s04_lightgbm.py, s05_mlp.py", "Tentativas 1 a 3 (busca, avaliação, figuras específicas)"],
    ["scripts/s06_stacking.py", "Tentativa extra: stacking"],
    ["scripts/s07_kaggle.py", "Envio das submissões e coleta das notas"],
    ["scripts/s08_compare.py", "Tabela e gráficos comparativos"],
    ["scripts/s09_report.py", "Gera este relatório a partir das saídas"],
    ["outputs/", "figures/ (PNG), tables/ (CSV), results/ (JSON de métricas e predições .npy), run_log.txt"],
    ["submissions/", "Os seis arquivos .csv enviados ao Kaggle"],
]
table("codigo", pd.DataFrame(codigo, columns=["Arquivo", "Função"]), "Arquivos do repositório.", col_widths=[5, 11.5], font=8)

rep.h("Apêndice C. Contribuições e uso de ferramentas de IA", 1)
rep.p("**Contribuições.** [Descrever o que cada integrante fez. Ex.: Guilherme Rodolfo: ...; Leonardo Ribeiro: ...]")
rep.p("**Uso de IA generativa.** [REVISAR para refletir fielmente o uso.] Ferramenta: Claude (Anthropic), via Claude "
      "Code. Tarefas: estruturação e escrita do código (pipeline, protocolo de avaliação, gráficos), depuração e redação "
      "de um rascunho deste relatório. Durante o processo, identificamos e corrigimos três problemas: o early stopping "
      "nativo da MLP baseado em acurácia; a falha silenciosa na busca da MLP (ordem das classes-base do estimador), "
      "que resultava em notas NaN em todas as configurações; e o vazamento do TargetEncoder no diagnóstico do LightGBM "
      "(Seção 3). Verificação: [descrever como a dupla conferiu, por exemplo: execução completa do código do início ao "
      "fim com resultados idênticos, comparação com os baselines, conferência dos números do relatório com outputs/ e "
      "revisão do texto]. A dupla é responsável por todo o conteúdo entregue.")

rep.page_break()
rep.h("Apêndice D. Hiperparâmetros e figuras complementares", 1)
table("espaco_busca", pd.DataFrame([
    ["Regressão Logística", "GridSearchCV (15)", "numéricos ∈ {padronização, splines 5 nós, splines 8 nós}; C ∈ {0,001; 0,01; 0,1; 1; 10}",
     f"splines 8 nós; C = {lr['best_params']['clf__C']:g}"],
    ["LightGBM", "RandomizedSearchCV (30)", "n_estimators {200, 400, 700, 1000}; learning_rate {0,01; 0,02; 0,03; 0,05; 0,1}; "
     "num_leaves {7, 15, 31, 63, 127}; min_child_samples {20, 50, 100, 200}; subsample {0,6; 0,8; 1}; "
     "colsample_bytree {0,4; 0,6; 0,8; 1}; reg_lambda {0; 1; 5; 10}",
     ", ".join(f"{k.replace('clf__', '')}={v}" for k, v in gb["best_params"].items())],
    ["MLP", "RandomizedSearchCV (12)", "camadas {(32), (64), (64, 32), (128, 64), (128, 64, 32)}; alpha {1e−5; 1e−4; 1e−3; 1e−2}; "
     "learning_rate_init {3e−4; 1e−3; 3e−3}; batch_size {256; 512; 1024}",
     ", ".join(f"{k.replace('clf__', '')}={v}" for k, v in mlp["best_params"].items())],
    ["Stacking", "–", "Regressão Logística (C = 1) sobre o logit das predições OOF",
     ", ".join(f"{k}={v}" for k, v in st["meta_coef"].items())],
], columns=["Técnica", "Busca (nº de configurações)", "Espaço de busca", "Escolhido"]),
    "Espaço de busca e configuração escolhida de cada técnica (resultados completos em outputs/tables/tuning_*.csv).",
    col_widths=[2.6, 2.6, 6.5, 4.8], font=7.5)
top = tun_lr.sort_values("rank_test_score")[["rep", "param_clf__C", "mean_test_score", "mean_train_score"]]
top.columns = ["Numéricos", "C", "AUC validação", "AUC treino"]
top["AUC validação"] = top["AUC validação"].map(fmt); top["AUC treino"] = top["AUC treino"].map(fmt)
top["C"] = top["C"].map(lambda v: f"{v:g}".replace(".", ","))
table("grade_lr", top, "Regressão Logística: AUC de todas as combinações da grade (média dos 5 folds).", font=8)
fig("comp_barras", FIG / "comparacao_barras.png", "Visão completa da comparação, incluindo os baselines (eixo y a partir "
    "de 0,45; maior = melhor).", 15)
fig("comp_folds", FIG / "comparacao_folds.png", "AUC de validação em cada um dos 5 folds (os mesmos para todas as "
    "técnicas): a ordem das técnicas se repete em todos os folds.", 12)
fig("roc_stack", FIG / "roc_cm_stacking.png", "Stacking no holdout: curva ROC e matriz de confusão.", 13)
fig("comp_roc", FIG / "comparacao_roc.png", "Curvas ROC de todas as técnicas e baselines no holdout (AUC na legenda).", 9.5)
fig("eda_corr", FIG / "eda_correlacao.png", "Correlação de Spearman entre atributos numéricos e o alvo (EDA).", 10)

assert rep.nfig == len(FIGS) and rep.ntab == len(TABS), (rep.nfig, rep.ntab)
import os
out = Path(os.environ.get("REPORT_OUT", ROOT / "report" / "ML_Kaggle_Rodolfo_Ribeiro.docx"))
rep.save(out)
print("Relatório salvo em", out)
