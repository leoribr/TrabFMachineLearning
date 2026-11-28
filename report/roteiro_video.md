# Roteiro do vídeo (meta: cerca de 10 min; limite: 8 a 12 min)

**G** = Guilherme · **L** = Leonardo. Os dois aparecem ou falam. Mostrem as figuras de
`outputs/figures/` (ou do relatório) na tela; não leiam código linha a linha.

---

## 1. Problema, métrica e dados (1 min 30 s): G
**Tela:** página do desafio no Kaggle e Tabela 1 do relatório.
- Desafio Playground S4E1: prever a probabilidade de o cliente fechar a conta (`Exited`).
- Métrica oficial: **ROC AUC**. Ela mede se o modelo **ordena** bem os clientes por risco; não depende de
  limiar. Por isso, todo modelo gera probabilidade.
- 165 mil clientes de treino, 110 mil de teste, sem ausentes, **21% de churn**. Dados sintéticos, gerados a
  partir de uma base real.

## 2. EDA e preparação (2 min): G
**Tela:** `eda_idade_saldo.png`, `eda_categoricas.png`.
- **Idade em U invertido:** 8% aos 25 a 30 anos, 64% aos 50 a 55, cai depois dos 60. É o atributo mais forte
  (AUC sozinho de 0,75).
- **Número de produtos não monotônico:** 2 produtos dá 6% de churn; 3 ou 4 dão 88%. Por isso virou categoria.
- Alemanha 38% contra 17%; inativos 30% contra 13%; saldo zero tem churn menor, o que gerou o indicador.
- id e CustomerId descartados (AUC 0,5). Surname com target encoding com cross-fitting.
- **Sem vazamento:** tudo dentro de Pipeline. Contar o caso do TargetEncoder no gráfico do LightGBM (fit +
  transform no treino inflava o treino; corrigido com fit_transform).

## 3. Protocolo (40 s): L
**Tela:** um esquema simples: 80% dev (5 folds) e 20% holdout.
- Holdout de 20% separado no início; CV de 5 folds no restante, **mesmos folds para todos**, semente 42.
- Hiperparâmetros só pela CV; o placar público **não foi usado** para decidir nada.
- Baselines: Dummy (0,5) e regra da idade (0,75).

## 4. As tentativas (3 min 30 s)
**4.1 Regressão Logística (L, 1 min).** Tela: `logreg_coeficientes.png`.
- Modelo linear, interpretável. Sem splines: 0,874; com splines: **0,883**. A EDA se confirmou.
- Gap treino-validação pequeno: o problema é viés (não captura interações), não sobreajuste.

**4.2 LightGBM (G, 1 min 15 s).** Tela: `lightgbm_curva_iteracoes.png` e `lightgbm_importancia.png`.
- Boosting de árvores; 30 configurações. Venceu: muitas árvores pequenas, learning rate baixo. **0,8935**.
- Curva: treino sobe sempre, validação estabiliza, sem perder generalização.
- Age e NumOfProducts somam cerca de 70% da importância, a mesma ordem da EDA.

**4.3 MLP (L, 1 min 15 s).** Tela: `mlp_curvas_perda.png`.
- Rede de 2 camadas (128, 64). O early stopping padrão usa **acurácia**, que com classes desbalanceadas parava
  na 1ª época; trocamos por early stopping pela log loss. **0,8910**.
- Busca plana: 12 configurações dentro de 0,0006 de diferença.
- Contar o bug encontrado: a busca falhava em silêncio (todas as notas NaN) por causa da ordem das classes-base;
  corrigido com `error_score="raise"`.

**Stacking (L, 15 s):** pesos LGBM 0,83, MLP 0,20, LogReg cerca de 0; ganho desprezível porque as predições
têm correlação de 0,99.

## 5. Comparação (2 min): G e L
**Tela:** Tabela 3 e `comparacao_zoom.png`.
- Mesma ordem nas 5 colunas: LogReg < MLP < LightGBM ≈ Stacking. Diferenças (0,003 a 0,011) maiores que o
  desvio-padrão entre folds (0,002).
- CV e holdout concordam em menos de 0,001. Kaggle público cerca de 0,005 abaixo, inclusive no baseline da
  idade, que não tem ajuste: é variação da amostra pública, não sobreajuste.
- **Por que as árvores ganharam:** interações e fronteiras abruptas (2 contra 3 produtos), coerente com a
  literatura de dados tabulares.
- Custo e interpretabilidade: LogReg leva 30 s e é explicável; LGBM é o melhor equilíbrio; MLP é o mais caro e
  o menos interpretável.

## 6. Conclusões e limitações (40 s): L
- LightGBM recomendado (Kaggle privado 0,8926); LogReg como alternativa explicável.
- Limitações: não usamos a base original; busca limitada; LogReg sem interações; limiar operacional depende do
  custo real de retenção.
