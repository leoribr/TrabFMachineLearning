"""Gera o relatório analítico (report/ML_Kaggle_Rodolfo_Ribeiro.docx).

Todos os números vêm de outputs/results/*.json e outputs/tables/*.csv, produzidos pelos
scripts s01 a s08. Rodar este script depois de s08_compare (com as notas do Kaggle).
Campos entre [colchetes] devem ser completados pela dupla antes de exportar para PDF.
"""
import json

import pandas as pd

from src.config import FIG, RES, ROOT, TAB
from docx.shared import Pt

from src.docx_helpers import Report, fmt, pct

GITHUB = "https://github.com/leoribr/TrabFMachineLearning"


def J(n):
    return json.load(open(RES / f"{n}.json", encoding="utf-8"))


eda = J("eda_summary")
R = {n: J(n) for n in ["baseline_dummy", "baseline_idade", "logreg", "lightgbm", "mlp", "stacking"]}
comp = pd.read_csv(TAB / "comparacao.csv").set_index("id")
cat = pd.read_csv(TAB / "eda_taxa_por_categoria.csv")
age = pd.read_csv(TAB / "eda_churn_idade.csv")
uni = pd.read_csv(TAB / "eda_auc_univariada.csv")
tun_lr = pd.read_csv(TAB / "tuning_logreg.csv")
tun_gb = pd.read_csv(TAB / "tuning_lightgbm.csv")
tun_mlp = pd.read_csv(TAB / "tuning_mlp.csv")
imp = pd.read_csv(TAB / "lightgbm_importancia.csv", index_col=0).iloc[:, 0]
curve = pd.read_csv(TAB / "lightgbm_curva_iteracoes.csv")
mlpc = pd.read_csv(TAB / "mlp_curva_epocas.csv")
corr = pd.read_csv(TAB / "correlacao_oof_modelos.csv", index_col=0)
ks = pd.read_csv(TAB / "kaggle_scores.csv")


def rate(attr, val):
    r = cat[(cat.atributo == attr) & (cat.valor.astype(str) == str(val))]
    return float(r.taxa_churn.iloc[0])


def K(n, col):
    return comp.loc[n, col]


def cr(n):
    return pd.read_csv(TAB / f"class_report_{n}.csv", index_col=0)


# tabela de busca da LogReg: identifica a representação pelo texto do ColumnTransformer
tun_lr["Representação dos numéricos"] = tun_lr["param_prep"].apply(
    lambda s: "splines (8 nós)" if "n_knots=8" in s else ("splines (5 nós)" if "Spline" in s else "padronização"))
lr_by_rep = tun_lr.groupby("Representação dos numéricos")["mean_test_score"].max()
gain_spline = lr_by_rep["splines (8 nós)"] - lr_by_rep["padronização"]

lr, gb, mlp, st = R["logreg"], R["lightgbm"], R["mlp"], R["stacking"]
age_peak = age.loc[age["mean"].idxmax()]
peak_it = int(curve.auc_val.idxmax()) + 1

rep = Report()
d = rep.doc

# ---------------------------------------------------------------- Identificação
t = d.add_paragraph(); t.alignment = 1
r = t.add_run("Previsão de Churn Bancário: comparação de modelo linear, ensemble de árvores e rede neural\n")
r.bold = True; r.font.size = Pt(16)
t.add_run("Trabalho Prático: Desafio Kaggle Binary Classification with a Bank Churn Dataset (Playground Series S4E1)").italic = True
rep.table(pd.DataFrame([
    ["Integrantes", "Guilherme Rodolfo · Leonardo Ribeiro"],
    ["Disciplina / Professor", "[nome da disciplina] / [nome do professor]"],
    ["Desafio", "https://www.kaggle.com/competitions/playground-series-s4e1"],
    ["Métrica oficial", "Área sob a curva ROC (ROC AUC), sobre a probabilidade prevista de Exited = 1"],
    ["Código-fonte", GITHUB],
    ["Vídeo", "[link do vídeo no YouTube (não listado) ou Google Drive]"],
    ["Data", "Dezembro de 2026"],
], columns=["Item", "Informação"]), "Identificação do trabalho.", col_widths=[4, 12], font=9.5)

# ---------------------------------------------------------------- Resumo
rep.h("Resumo", 1)
rep.p(
    f"Este trabalho compara três famílias de aprendizado supervisionado na previsão de cancelamento de "
    f"contas bancárias (churn) no desafio Playground Series S4E1 do Kaggle, avaliado pela ROC AUC. A base tem "
    f"{eda['n_train']:_} clientes de treino e {eda['n_test']:_} de teste, sem valores ausentes, com "
    f"{pct(eda['churn_rate'])} de churn. A análise exploratória mostrou relações fortemente não lineares "
    f"(idade em forma de U invertido e número de produtos não monotônico), o que orientou a preparação dos dados. "
    f"Com um protocolo único (holdout estratificado de 20% e validação cruzada de 5 folds com semente fixa), "
    f"comparamos uma Regressão Logística com splines, um LightGBM e uma rede neural MLP, além de um stacking das três. "
    f"O LightGBM obteve a melhor AUC de validação ({fmt(K('lightgbm', 'AUC validação (CV)'))}) e no Kaggle "
    f"(público {fmt(K('lightgbm', 'Kaggle público'), 5)}, privado {fmt(K('lightgbm', 'Kaggle privado'), 5)}), seguido da "
    f"MLP ({fmt(K('mlp', 'AUC validação (CV)'))}) e da Regressão Logística ({fmt(K('logreg', 'AUC validação (CV)'))}). "
    f"Todos superaram com folga o baseline da idade ({fmt(K('baseline_idade', 'AUC validação (CV)'))}). O stacking "
    f"praticamente empatou com o LightGBM, porque as predições dos modelos de base são muito correlacionadas. A ordem "
    f"das técnicas foi a mesma na validação cruzada, no holdout e nos dois placares do Kaggle.".replace("_", "."))

# ---------------------------------------------------------------- 1 Introdução
rep.h("1. Introdução", 1)
rep.p("Reter clientes costuma custar menos do que conquistar novos. Por isso, prever quais correntistas tendem a "
      "encerrar a conta permite ao banco direcionar ações de retenção. O desafio pede, para cada cliente do teste, "
      "a probabilidade de Exited = 1 (cliente saiu). A métrica oficial é a ROC AUC: ela mede a qualidade da "
      "**ordenação** dos clientes por risco, não depende de limiar de decisão e é insensível à proporção de classes. "
      "Por isso, todos os modelos geram probabilidades (predict_proba), e a métrica é a mesma em todas as etapas.")
rep.p("Os dados são sintéticos: o Kaggle os gerou com um modelo treinado sobre a base pública "
      "Bank Customer Churn Prediction, então as distribuições são parecidas, mas não idênticas, às reais. O objetivo é "
      "aplicar o ciclo completo de aprendizado de máquina e comparar de forma crítica três técnicas distintas: "
      "(i) um modelo linear (Regressão Logística), (ii) um ensemble de árvores por gradient boosting (LightGBM) e "
      "(iii) uma rede neural (perceptron multicamadas). Como tentativa extra, avaliamos (iv) um stacking das três.")

# ---------------------------------------------------------------- 2 Dados e EDA
rep.h("2. Dados e análise exploratória", 1)
rep.p(f"O arquivo de treino tem {eda['n_train']:_} linhas e {eda['n_cols']} colunas; o de teste, {eda['n_test']:_} linhas "
      f"(sem a coluna-alvo). Não há valores ausentes em nenhum dos arquivos nem linhas duplicadas (ignorando o id). "
      f"Os atributos são: identificadores (id, CustomerId, Surname); demográficos (Geography, Gender, Age); "
      f"relação com o banco (Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember); e financeiros (CreditScore, "
      f"EstimatedSalary). A Tabela 2 resume os achados que guiaram a preparação.".replace("_", "."))
rep.fig(FIG / "eda_alvo.png", f"Distribuição da variável-alvo: {pct(eda['churn_rate'])} de churn (desbalanceamento moderado).", 6.5)

rows = [
    ["Desbalanceamento", f"{pct(eda['churn_rate'])} de churn",
     "Divisões estratificadas; métrica AUC (insensível à prior); sem reamostragem."],
    ["Idade (Age)", f"Churn sobe de {pct(age['mean'].iloc[1], 0)} (25 a 30 anos) para {pct(age_peak['mean'], 0)} "
     f"({age_peak.iloc[0]}) e cai para {pct(age['mean'].iloc[-1], 0)} acima de 70: U invertido. É o atributo "
     f"isolado mais forte (AUC {fmt(eda['auc_univariada']['Age'], 3)}).",
     "Splines cúbicas no modelo linear; árvores e MLP capturam a forma sozinhos."],
    ["NumOfProducts", f"Não monotônico: 1 produto {pct(rate('NumOfProducts', 1), 0)}, 2 produtos "
     f"{pct(rate('NumOfProducts', 2), 0)}, 3 a 4 produtos {pct(rate('NumOfProducts', 3), 0)}.",
     "Tratado como categoria (one-hot), não como número."],
    ["Balance", f"{pct(eda['balance_zero_frac'], 0)} dos clientes têm saldo zero, com churn de "
     f"{pct(eda['churn_balance_zero'], 0)}, contra {pct(eda['churn_balance_pos'], 0)} com saldo positivo.",
     "Indicador binário BalanceZero."],
    ["Geography / Gender", f"Alemanha {pct(rate('Geography', 'Germany'), 0)}, contra cerca de "
     f"{pct(rate('Geography', 'France'), 0)} em França e Espanha; mulheres {pct(rate('Gender', 'Female'), 0)}, "
     f"homens {pct(rate('Gender', 'Male'), 0)}.", "One-hot."],
    ["IsActiveMember", f"Inativos {pct(rate('IsActiveMember', 0.0), 0)}, contra {pct(rate('IsActiveMember', 1.0), 0)} dos ativos.",
     "Mantido binário."],
    ["Pouco informativos", f"CreditScore, EstimatedSalary, Tenure e HasCrCard: AUC univariada ≤ "
     f"{fmt(max(eda['auc_univariada'][c] for c in ['CreditScore', 'EstimatedSalary', 'Tenure', 'HasCrCard']), 3)}.",
     "Mantidos (podem interagir com outros atributos); a regularização limita o ruído."],
    ["Identificadores", f"id e CustomerId sem poder preditivo (AUC {fmt(eda['auc_univariada']['id'], 3)} e "
     f"{fmt(eda['auc_univariada']['CustomerId'], 3)}). Surname tem {eda['surname_unique']:_} valores distintos "
     f"(o mais frequente aparece {eda['surname_top_freq']:_} vezes) e só {pct(eda['surname_test_unseen_frac'], 2)} "
     f"dos sobrenomes do teste não aparecem no treino.".replace("_", "."),
     "id e CustomerId descartados; Surname com target encoding com cross-fitting (Seção 3)."],
    ["Treino x teste", f"Distribuições praticamente iguais (estatística KS máxima {fmt(eda['max_ks_train_test'], 4)}).",
     "A validação interna deve prever bem o placar do Kaggle."],
]
rep.table(pd.DataFrame(rows, columns=["Aspecto", "Achado (dados de treino)", "Decisão na preparação"]),
          "Principais achados da EDA e decisões decorrentes.", col_widths=[3, 8, 5.5], font=8)
rep.fig(FIG / "eda_numericas.png", "Distribuições dos atributos numéricos por classe. Age separa bem as classes; "
        "Balance mostra a massa em zero; CreditScore e EstimatedSalary quase se sobrepõem.")
rep.fig(FIG / "eda_categoricas.png", "Taxa de churn por atributo categórico (a linha tracejada é a média geral). "
        "Destaques: NumOfProducts com 3 ou 4 produtos (88%), Alemanha (38%) e clientes inativos (30%).")
rep.fig(FIG / "eda_idade_saldo.png", "Relação não linear entre idade e churn (esquerda) e efeito do saldo zerado (direita).", 14)

# ---------------------------------------------------------------- 3 Preparação
rep.h("3. Preparação dos dados", 1)
rep.p("Toda transformação que depende de estatísticas dos dados (escala, codificação, splines, target encoding) "
      "fica **dentro de um Pipeline do scikit-learn**. Assim, em cada fold da validação cruzada, ela é ajustada "
      "apenas nas linhas de treino daquele fold e só aplicada à validação. Os únicos atributos criados fora do "
      "pipeline são calculados linha a linha (BalanceZero, e NumOfProducts como texto) e, portanto, não carregam "
      "informação de outras linhas. Não há valores ausentes a tratar. Também não removemos outliers nem usamos "
      "reamostragem, como SMOTE: a AUC não exige classes balanceadas, e os extremos de Age e Balance são legítimos.")
rep.bullets([
    "**Descartados:** id e CustomerId (identificadores, AUC univariada ≈ 0,5).",
    "**Surname (alta cardinalidade):** TargetEncoder do scikit-learn, que substitui cada sobrenome pela taxa média "
    "de churn suavizada. Em fit_transform ele usa cross-fitting interno (5 partes): a codificação de uma linha de treino "
    "nunca usa o próprio alvo dessa linha.",
    "**Regressão Logística:** splines cúbicas (5 ou 8 nós, escolhidos na busca) e padronização nos numéricos; one-hot em "
    "Geography, Gender e NumOfProducts.",
    "**LightGBM:** numéricos sem transformação (árvores são invariantes a transformações monotônicas); categorias "
    "como códigos ordinais.",
    "**MLP:** padronização dos numéricos (o gradiente descendente exige escalas comparáveis) e one-hot nas categorias.",
])
rep.p("**Vazamento detectado durante o desenvolvimento.** No primeiro script do diagnóstico da Figura 8, o "
      "pré-processador foi ajustado com fit e depois aplicado com transform às mesmas linhas de treino. Com isso, o "
      "TargetEncoder deixou de usar o cross-fitting, e cada linha de treino recebeu a média do sobrenome calculada "
      "com o próprio alvo. O resultado foi uma curva enganosa: a AUC de validação atingia o pico em cerca de 150 "
      "árvores e caía para 0,882 depois disso. Trocar por fit_transform corrigiu o problema (pico em "
      f"{peak_it} árvores, {fmt(curve.auc_val.max())}). As métricas oficiais não foram afetadas, porque são calculadas "
      "com o Pipeline completo, que chama fit_transform corretamente.")

# ---------------------------------------------------------------- 4 Metodologia
rep.h("4. Metodologia experimental", 1)
rep.p("Usamos o mesmo protocolo para todas as técnicas, implementado em uma única função (src/evaluation.py), "
      "sempre com semente 42:")
rep.bullets([
    f"**Holdout estratificado de 20%** (33.007 clientes), separado antes de qualquer ajuste e nunca usado para escolher "
    f"hiperparâmetros. Dá uma estimativa independente do desempenho.",
    "**Validação cruzada estratificada de 5 folds** sobre os 80% restantes (conjunto dev, 132.027 clientes), com "
    "**os mesmos folds para todas as técnicas**. Os hiperparâmetros são ajustados por GridSearchCV ou "
    "RandomizedSearchCV com esses folds. Para a configuração escolhida, registramos a AUC média de treino e de "
    "validação dos folds, além das predições out-of-fold (OOF).",
    "**Modelo final:** a configuração escolhida é re-treinada em dev + holdout (100% do treino) para prever o teste "
    "e gerar a submissão.",
    "**Métrica:** ROC AUC (oficial) em todas as etapas. Como complemento, reportamos log loss, matriz de confusão e "
    "precisão/recall por classe no holdout, com o limiar que maximiza a estatística de Youden (TPR − FPR) nas "
    "predições OOF, ou seja, também sem olhar o holdout.",
    "**Baselines:** (a) DummyClassifier com a prior, cuja AUC é 0,5 por construção; (b) uma regra sem aprendizado "
    "que usa a idade como escore. Qualquer técnica deve superar (b) com folga. Isso também confirma que o alvo está "
    "correto: se o identificador tivesse sido usado como alvo, por exemplo, nenhum modelo passaria de 0,5.",
    "**O placar público do Kaggle não foi usado para nenhuma decisão.** Cada técnica foi submetida uma única vez, "
    "com a configuração escolhida pela validação cruzada.",
])

# ---------------------------------------------------------------- 5 Tentativas
rep.h("5. Tentativas", 1)
rep.h("5.0 Baselines", 2)
rep.p(f"O Dummy obteve AUC 0,5 em todas as etapas. A regra da idade, que não aprende nada além do sinal da relação, "
      f"atingiu {fmt(K('baseline_idade', 'AUC validação (CV)'))} na CV, {fmt(K('baseline_idade', 'AUC holdout'))} no holdout e "
      f"{fmt(K('baseline_idade', 'Kaggle público'), 5)}/{fmt(K('baseline_idade', 'Kaggle privado'), 5)} no Kaggle "
      f"(público/privado). Esse é o patamar mínimo: um modelo que não supere 0,75 não aproveita o restante dos atributos.")

rep.h("5.1 Tentativa 1: Regressão Logística (modelo linear)", 2)
rep.p("Modelo linear nos parâmetros: a log-chance de churn é uma soma ponderada dos atributos. Escolhemos essa "
      "técnica por ser rápida, estável e interpretável (cada coeficiente tem leitura direta). Seu limite é não "
      "capturar não linearidades nem interações por conta própria. Para atacar a primeira limitação, apontada pela "
      "EDA, oferecemos à busca a opção de expandir os numéricos em splines cúbicas. Grade (GridSearchCV, 15 combinações): "
      "representação dos numéricos ∈ {padronização, splines com 5 nós, splines com 8 nós} × C ∈ {0,001; 0,01; 0,1; 1; 10} "
      "(regularização L2).")
rep.p(f"A melhor configuração usou **splines com 8 nós e C = {lr['best_params']['clf__C']:g}**. A troca de padronização "
      f"por splines elevou a AUC de validação de {fmt(lr_by_rep['padronização'])} para {fmt(lr_by_rep['splines (8 nós)'])} "
      f"(+{fmt(gain_spline)}), o que confirma o achado da EDA de que a idade tem efeito não linear. Com C ≥ 0,1, o "
      f"resultado praticamente não muda: com 132 mil linhas e cerca de 50 colunas, há pouca variância a controlar. "
      f"O modelo atingiu AUC de {fmt(lr['cv_train_auc'])} no treino e {fmt(lr['cv_val_auc'])} ± {fmt(lr['cv_val_auc_std'])} "
      f"na validação. O gap pequeno ({fmt(lr['cv_train_auc'] - lr['cv_val_auc'])}) indica baixo sobreajuste: o limite "
      f"aqui é viés, não variância. Os maiores coeficientes (Figura 5) reproduzem a EDA: 3 ou 4 produtos e Alemanha "
      f"aumentam o risco; 2 produtos, ser membro ativo e ser homem reduzem.")
rep.fig(FIG / "logreg_coeficientes.png", "Regressão Logística: os 20 maiores coeficientes (atributos padronizados). "
        "Age_sp_k são as bases da spline da idade.", 11)
rep.fig(FIG / "roc_cm_logreg.png", f"Regressão Logística: curva ROC e matriz de confusão no holdout "
        f"(limiar de Youden = {fmt(lr['threshold_youden_oof'], 3)}).", 14)

rep.h("5.2 Tentativa 2: LightGBM (ensemble de árvores com gradient boosting)", 2)
rep.p("O gradient boosting constrói árvores de decisão em sequência, cada uma corrigindo os resíduos das anteriores. "
      "Ele captura não linearidades e interações (por exemplo, idade × número de produtos) sem engenharia manual, e "
      "costuma ser o estado da arte em dados tabulares. O LightGBM foi escolhido por ser eficiente em bases grandes. "
      f"Busca: RandomizedSearchCV com 30 configurações sobre n_estimators, learning_rate, num_leaves, min_child_samples, "
      f"subsample, colsample_bytree e reg_lambda (o espaço completo está no Apêndice A). A AUC de validação variou entre "
      f"{fmt(tun_gb.mean_test_score.min())} e {fmt(tun_gb.mean_test_score.max())} entre as configurações.")
bp = gb["best_params"]
rep.p(f"A melhor configuração foi **{bp['clf__n_estimators']} árvores, learning_rate = {bp['clf__learning_rate']}, "
      f"num_leaves = {bp['clf__num_leaves']}, min_child_samples = {bp['clf__min_child_samples']}, subsample = "
      f"{bp['clf__subsample']} e reg_lambda = {bp['clf__reg_lambda']}**: muitas árvores pequenas, com taxa de aprendizado "
      f"baixa e subamostragem, um regime bem regularizado. AUC de {fmt(gb['cv_train_auc'])} no treino e "
      f"{fmt(gb['cv_val_auc'])} ± {fmt(gb['cv_val_auc_std'])} na validação. O gap ({fmt(gb['cv_train_auc'] - gb['cv_val_auc'])}) "
      f"é o maior das três técnicas, o que é esperado em um modelo mais flexível. Mesmo assim, a Figura 8 mostra que a "
      f"AUC de validação não cai com o aumento de árvores: ela se estabiliza em torno da quantidade escolhida, enquanto "
      f"a de treino continua subindo. Ou seja, o gap ainda não se traduz em perda de generalização. Na importância por "
      f"ganho (Figura 7), Age ({pct(imp['Age'], 0)}) e NumOfProducts ({pct(imp['NumOfProducts'], 0)}) concentram quase "
      f"70% do total, seguidos de IsActiveMember, Balance e Geography. É a mesma ordem da AUC univariada da EDA.")
rep.fig(FIG / "lightgbm_importancia.png", "LightGBM: importância dos atributos por ganho (fração do total).", 10)
rep.fig(FIG / "lightgbm_curva_iteracoes.png", "LightGBM: AUC de treino e de validação a cada árvore adicionada, no fold 1 "
        "(eixo y é escore; maior = melhor). A linha tracejada marca o número de árvores escolhido pela CV.", 11)
rep.fig(FIG / "roc_cm_lightgbm.png", f"LightGBM: curva ROC e matriz de confusão no holdout "
        f"(limiar de Youden = {fmt(gb['threshold_youden_oof'], 3)}).", 14)

rep.h("5.3 Tentativa 3: Rede neural (perceptron multicamadas)", 2)
bp = mlp["best_params"]
rep.p("O MLP aprende representações não lineares por meio de camadas ocultas com ativação ReLU, treinadas pelo "
      "otimizador Adam para minimizar a log loss. Usamos o MLPClassifier do scikit-learn treinado época a época "
      "(partial_fit), com **early stopping pela log loss** de uma validação interna de 10%, separada do treino "
      "recebido (paciência de 10 épocas, mantendo os pesos da melhor época). Implementamos esse controle (src/models.py) "
      "porque o early stopping nativo do MLPClassifier monitora a **acurácia**. Com 21% de churn, a acurácia quase não "
      "se mexe e, em testes preliminares, interrompia o treino já na 1ª época. Busca: RandomizedSearchCV com 12 "
      "configurações sobre arquitetura {(32), (64), (64, 32), (128, 64), (128, 64, 32)}, alpha (L2) "
      "{1e−5 … 1e−2}, taxa de aprendizado {3e−4, 1e−3, 3e−3} e tamanho de lote {256, 512, 1024}.")
rep.p(f"A melhor configuração usou **duas camadas ocultas {bp['clf__hidden_layer_sizes']}, alpha = {bp['clf__alpha']}, "
      f"taxa de aprendizado = {bp['clf__learning_rate_init']} e lote = {bp['clf__batch_size']}**. A busca foi notavelmente "
      f"plana: as 12 configurações ficaram entre {fmt(tun_mlp.mean_test_score.min())} e {fmt(tun_mlp.mean_test_score.max())}. "
      f"Isso indica que, com early stopping, a capacidade da rede não é o fator limitante. AUC de {fmt(mlp['cv_train_auc'])} "
      f"no treino e {fmt(mlp['cv_val_auc'])} ± {fmt(mlp['cv_val_auc_std'])} na validação. Na curva de perda (Figura 10), "
      f"a perda de treino continua caindo, enquanto a de validação estabiliza por volta da 15ª época. O early stopping "
      f"escolheu a época {mlp['best_epoch']} (de {mlp['n_epochs']} executadas), contendo o sobreajuste.")
rep.fig(FIG / "mlp_curvas_perda.png", "MLP: log loss por época no treino e na validação interna (eixo y é erro; "
        "menor = melhor). A linha tracejada marca a época cujos pesos foram mantidos.", 11)
rep.fig(FIG / "roc_cm_mlp.png", f"MLP: curva ROC e matriz de confusão no holdout "
        f"(limiar de Youden = {fmt(mlp['threshold_youden_oof'], 3)}).", 14)

rep.h("5.4 Tentativa extra: stacking", 2)
mc = st["meta_coef"]
rep.p(f"Uma regressão logística (meta-modelo) recebe o logit das predições OOF das três técnicas e aprende como "
      f"combiná-las. Como cada predição OOF vem de um modelo que não viu aquela linha, o meta-modelo não aprende com "
      f"predições otimistas. Os pesos aprendidos foram LightGBM = {fmt(mc['lightgbm'], 2)}, MLP = {fmt(mc['mlp'], 2)} e "
      f"Regressão Logística = {fmt(mc['logreg'], 2)}: o meta-modelo praticamente descartou o modelo linear. "
      f"A AUC de validação foi {fmt(st['cv_val_auc'])} e a do holdout, {fmt(st['holdout_auc'])}, ganhos inferiores a "
      f"0,0002 sobre o LightGBM sozinho. Já a média simples das três probabilidades piorou o holdout "
      f"({fmt(st['holdout_auc_media_simples'])}), porque dá peso igual ao modelo mais fraco. O motivo do ganho pequeno é a baixa diversidade: "
      f"a correlação de Spearman entre as predições OOF é {fmt(corr.loc['lightgbm', 'mlp'], 3)} entre LightGBM e MLP e "
      f"{fmt(corr.loc['logreg', 'lightgbm'], 3)} entre LightGBM e Regressão Logística. Os três modelos erram nos mesmos clientes.")

# ---------------------------------------------------------------- 6 Comparação
rep.h("6. Comparação e discussão", 1)
cols = ["Técnica", "AUC treino (CV)", "AUC validação (CV)", "DP validação", "AUC holdout", "Kaggle público",
        "Kaggle privado", "Tempo de ajuste (s)", "Tempo de treino (s)"]
tab = comp.reset_index()[cols].copy()
for c in cols[1:7]:
    tab[c] = tab[c].map(lambda v: fmt(v, 4))
tab["Tempo de ajuste (s)"] = comp["Tempo de ajuste (s)"].map(lambda v: fmt(v, 0) if v > 1 else "–").values
tab["Tempo de treino (s)"] = comp["Tempo de treino (s)"].map(lambda v: fmt(v, 1)).values
tab.columns = ["Técnica", "Treino (CV)", "Validação (CV)", "DP", "Holdout", "Kaggle público", "Kaggle privado",
               "Busca (s)", "Treino (s)"]
rep.table(tab, "Comparação final (ROC AUC). Treino e validação: média dos 5 folds com a melhor configuração. "
          "DP: desvio-padrão entre folds. Busca: tempo da busca de hiperparâmetros. Treino: um ajuste no dev (CPU de 16 núcleos).",
          font=8)
rep.fig(FIG / "comparacao_zoom.png", "Treino, validação (com desvio-padrão entre folds), holdout e Kaggle por técnica "
        "(eixo y ampliado; maior = melhor).", 14.5)
rep.p("**Por que o LightGBM venceu.** A EDA mostrou que o sinal está concentrado em relações não lineares e em "
      "interações: o risco associado à idade depende do número de produtos, de ser membro ativo e do país. As árvores "
      "representam essas regiões por partições sucessivas sem precisar de especificação manual. A Regressão Logística "
      "só ganhou não linearidade com as splines (+0,009 de AUC) e continua sem interações, por isso tem o maior viés: "
      f"o gap treino-validação é pequeno ({fmt(lr['cv_train_auc'] - lr['cv_val_auc'])}), mas o patamar é mais baixo. O MLP "
      "pode, em princípio, aprender interações, mas ficou cerca de 0,0025 atrás do LightGBM. Esse resultado é coerente "
      "com a literatura sobre dados tabulares (Grinsztajn et al., 2022): redes neurais tendem a suavizar demais funções "
      "com fronteiras abruptas (como 2 contra 3 produtos), sofrem mais com atributos pouco informativos e são mais "
      "sensíveis à representação de entrada.")
rep.p("**Treino × validação × Kaggle.** Em todas as técnicas, a ordem foi a mesma nas cinco colunas da Tabela 3, "
      "e as diferenças entre técnicas (0,003 a 0,011) são maiores que o desvio-padrão entre folds (cerca de 0,002). "
      "Isso dá confiança de que a comparação não é fruto de ruído. A validação cruzada e o holdout concordaram em "
      "menos de 0,001 em todos os modelos, como esperado, já que a EDA mostrou treino e teste com a mesma distribuição. "
      "As notas do Kaggle ficaram cerca de 0,005 abaixo no placar público e cerca de 0,0015 abaixo no privado. A "
      f"diferença atinge também o baseline da idade (público {fmt(K('baseline_idade', 'Kaggle público'), 4)} contra privado "
      f"{fmt(K('baseline_idade', 'Kaggle privado'), 4)}), que não tem parâmetros ajustados. Portanto, ela reflete a "
      "variação amostral da partição pública do teste, não sobreajuste dos modelos. Como não usamos o placar público "
      "para escolher nada, a nota privada é uma estimativa honesta.")
rep.p(f"**Custo e interpretabilidade.** A Regressão Logística é a mais barata (busca completa em "
      f"{fmt(lr['tuning_time_s'], 0)} s, ajuste em {fmt(lr['fit_time_dev_s'], 1)} s) e a mais interpretável: um gerente "
      f"entende diretamente que ter 3 produtos multiplica a chance de saída. O LightGBM custou cerca de 6 vezes mais na "
      f"busca, mas treina em poucos segundos e oferece importâncias de atributos. O MLP teve o maior custo de treino "
      f"({fmt(mlp['fit_time_dev_s'], 0)} s por ajuste), o pior desempenho entre os dois modelos não lineares e é o menos "
      f"interpretável. Em produção, o LightGBM é a melhor escolha. A Regressão Logística perde só cerca de 0,01 de AUC e "
      f"seria uma alternativa defensável se a explicabilidade fosse requisito regulatório. O stacking não compensa a "
      f"complexidade adicional.")
rep.p(f"**Desempenho operacional.** No holdout, com o limiar de Youden, o LightGBM identifica {pct(cr('lightgbm').loc['Saiu (1)', 'recall'], 0)} "
      f"dos clientes que saem (recall), com precisão de {pct(cr('lightgbm').loc['Saiu (1)', 'precision'], 0)}: cerca de "
      f"metade dos clientes sinalizados realmente sai. Para uma campanha de retenção de baixo custo, como um contato "
      f"ou uma oferta, esse equilíbrio é razoável. O limiar pode ser ajustado conforme o custo de cada erro, sem "
      f"alterar a AUC. A Tabela 4 traz as métricas por classe.")
crt = []
for n, lab in [("logreg", "Regressão Logística"), ("lightgbm", "LightGBM"), ("mlp", "MLP"), ("stacking", "Stacking")]:
    c = cr(n)
    crt.append([lab, fmt(c.loc["Saiu (1)", "precision"], 3), fmt(c.loc["Saiu (1)", "recall"], 3),
                fmt(c.loc["Saiu (1)", "f1-score"], 3), fmt(c.loc["Ficou (0)", "precision"], 3),
                fmt(c.loc["Ficou (0)", "recall"], 3), fmt(c.loc["accuracy", "precision"], 3)])
rep.table(pd.DataFrame(crt, columns=["Técnica", "Precisão (saiu)", "Recall (saiu)", "F1 (saiu)", "Precisão (ficou)",
                                     "Recall (ficou)", "Acurácia"]),
          "Métricas por classe no holdout (limiar de Youden escolhido nas predições OOF).", font=8.5)
rep.fig(FIG / "comparacao_roc.png", "Curvas ROC de todas as técnicas no holdout (AUC na legenda).", 9.5)

# ---------------------------------------------------------------- 7 Conclusão
rep.h("7. Conclusão", 1)
rep.p(f"Comparamos três famílias de modelos sob um protocolo único e sem vazamento. O ensemble de árvores "
      f"(LightGBM) foi o melhor em todas as etapas (validação {fmt(gb['cv_val_auc'])}, Kaggle privado "
      f"{fmt(K('lightgbm', 'Kaggle privado'), 5)}), seguido do MLP e da Regressão Logística. Todos ficaram muito acima "
      f"do baseline da idade (cerca de 0,75). A EDA foi decisiva: identificar as não linearidades de Age e NumOfProducts "
      f"explicou tanto o ganho das splines no modelo linear quanto a vantagem das árvores. A consistência entre CV, "
      f"holdout e Kaggle validou o protocolo. O stacking mostrou que combinar modelos muito correlacionados traz ganho "
      f"desprezível.")
rep.p("**Limitações e trabalhos futuros:** (i) não exploramos a base original que deu origem aos dados sintéticos, "
      "que alguns participantes concatenaram ao treino; (ii) a busca de hiperparâmetros foi limitada (30 e 12 "
      "configurações), e uma otimização bayesiana poderia ganhar alguns milésimos; (iii) a Regressão Logística poderia "
      "receber interações explícitas (como Age × NumOfProducts); (iv) outros boostings, como CatBoost, poderiam "
      "aumentar a diversidade do stacking; (v) o limiar operacional deveria ser definido a partir dos custos reais de "
      "retenção.")

# ---------------------------------------------------------------- Referências
rep.h("Referências", 1)
for ref in [
    "FAWCETT, T. An introduction to ROC analysis. Pattern Recognition Letters, v. 27, n. 8, p. 861–874, 2006.",
    "GRINSZTAJN, L.; OYALLON, E.; VAROQUAUX, G. Why do tree-based models still outperform deep learning on typical "
    "tabular data? In: NeurIPS Datasets and Benchmarks Track, 2022.",
    "HASTIE, T.; TIBSHIRANI, R.; FRIEDMAN, J. The Elements of Statistical Learning. 2. ed. Springer, 2009.",
    "KAGGLE. Binary Classification with a Bank Churn Dataset (Playground Series – Season 4, Episode 1), 2024. "
    "Disponível em: https://www.kaggle.com/competitions/playground-series-s4e1.",
    "KE, G. et al. LightGBM: A highly efficient gradient boosting decision tree. In: Advances in Neural Information "
    "Processing Systems 30, 2017.",
    "KINGMA, D. P.; BA, J. Adam: A method for stochastic optimization. In: ICLR, 2015.",
    "MICCI-BARRECA, D. A preprocessing scheme for high-cardinality categorical attributes in classification and "
    "prediction problems. ACM SIGKDD Explorations, v. 3, n. 1, p. 27–32, 2001.",
    "PEDREGOSA, F. et al. Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, v. 12, "
    "p. 2825–2830, 2011.",
    "SCIKIT-LEARN. Common pitfalls and recommended practices. Disponível em: "
    "https://scikit-learn.org/stable/common_pitfalls.html.",
    "WOLPERT, D. H. Stacked generalization. Neural Networks, v. 5, n. 2, p. 241–259, 1992.",
]:
    rep.p(ref, align_justify=False)

# ---------------------------------------------------------------- Apêndices
rep.page_break()
rep.h("Apêndice A: Hiperparâmetros e buscas", 1)
rep.p("Os resultados completos de cada busca estão em outputs/tables/tuning_*.csv.")
rep.table(pd.DataFrame([
    ["Regressão Logística", "GridSearchCV (15)", "numéricos ∈ {padronização, splines 5 nós, splines 8 nós}; C ∈ {0,001; 0,01; 0,1; 1; 10}",
     f"splines 8 nós; C = {lr['best_params']['clf__C']:g}"],
    ["LightGBM", "RandomizedSearchCV (30)", "n_estimators {200, 400, 700, 1000}; learning_rate {0,01 … 0,1}; num_leaves {7 … 127}; "
     "min_child_samples {20 … 200}; subsample {0,6; 0,8; 1}; colsample_bytree {0,4 … 1}; reg_lambda {0; 1; 5; 10}",
     ", ".join(f"{k.replace('clf__', '')}={v}" for k, v in gb["best_params"].items())],
    ["MLP", "RandomizedSearchCV (12)", "camadas {(32), (64), (64, 32), (128, 64), (128, 64, 32)}; alpha {1e−5 … 1e−2}; "
     "learning_rate_init {3e−4; 1e−3; 3e−3}; batch_size {256; 512; 1024}; early stopping pela log loss (paciência 10)",
     ", ".join(f"{k.replace('clf__', '')}={v}" for k, v in mlp["best_params"].items())],
    ["Stacking", "–", "Regressão Logística (C = 1) sobre o logit das predições OOF",
     ", ".join(f"{k}={v}" for k, v in st["meta_coef"].items())],
], columns=["Técnica", "Busca (nº configurações)", "Espaço de busca", "Escolhido"]),
    "Espaço de busca e configuração escolhida de cada técnica.", col_widths=[2.6, 2.6, 6.5, 4.8], font=7.5)
top = tun_lr.sort_values("rank_test_score")[["Representação dos numéricos", "param_clf__C", "mean_test_score", "mean_train_score"]].head(15)
top.columns = ["Numéricos", "C", "AUC validação", "AUC treino"]
top["AUC validação"] = top["AUC validação"].map(fmt); top["AUC treino"] = top["AUC treino"].map(fmt)
top["C"] = top["C"].map(lambda v: f"{v:g}".replace(".", ","))
rep.table(top, "Regressão Logística: resultado de todas as combinações da grade.", font=8)
rep.fig(FIG / "comparacao_folds.png", "AUC de validação em cada um dos 5 folds (os mesmos para todas as técnicas).", 12)
rep.fig(FIG / "comparacao_barras.png", "Visão completa, incluindo os baselines (eixo y a partir de 0,45).", 15)
rep.fig(FIG / "roc_cm_stacking.png", "Stacking: curva ROC e matriz de confusão no holdout.", 14)
rep.fig(FIG / "eda_correlacao.png", "Correlação de Spearman entre atributos numéricos e o alvo (EDA).", 10)

rep.h("Apêndice B: Submissões no Kaggle", 1)
rep.p("**[INSERIR AQUI a captura de tela da página My Submissions** "
      "(https://www.kaggle.com/competitions/playground-series-s4e1/submissions), mostrando todas as submissões, "
      "datas e pontuações.]")
kk = ks[["arquivo", "descricao", "data", "public", "private"]].copy()
kk["data"] = kk["data"].str[:16]
kk["public"] = kk["public"].map(lambda v: fmt(v, 5)); kk["private"] = kk["private"].map(lambda v: fmt(v, 5))
kk.columns = ["Arquivo", "Descrição", "Data (UTC)", "Público", "Privado"]
rep.table(kk, "Submissões tardias registradas via API do Kaggle (scripts/s07_kaggle.py).", font=8)

rep.h("Apêndice C: Uso de ferramentas de IA generativa", 1)
rep.p("[REVISAR E COMPLETAR com a descrição fiel do uso.] Ferramenta: Claude (Anthropic), via Claude Code. "
      "Tarefas: apoio na estruturação e escrita do código (pipeline, protocolo de avaliação, gráficos), na depuração "
      "e na redação de um rascunho deste relatório. Problemas identificados e corrigidos no processo: early stopping "
      "nativo do MLP baseado em acurácia; falha silenciosa na busca do MLP (ordem das classes-base do estimador), que "
      "resultava em todas as notas NaN; e vazamento do TargetEncoder no diagnóstico do LightGBM (Seção 3). "
      "Verificação: [descrever como a dupla conferiu, por exemplo: execução completa do código, comparação com o "
      "baseline, conferência de cada número do relatório com outputs/, leitura e revisão do texto]. A dupla é "
      "responsável por todo o conteúdo entregue.")

out = ROOT / "report" / "ML_Kaggle_Rodolfo_Ribeiro.docx"
out.parent.mkdir(exist_ok=True)
rep.save(out)
print("Relatório salvo em", out)
