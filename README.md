# Trabalho Prático: Desafio Kaggle *Binary Classification with a Bank Churn Dataset* (Playground Series S4E1)

Previsão da probabilidade de um cliente encerrar a conta no banco (`Exited`).
**Métrica oficial: área sob a curva ROC (AUC).**

Desafio: https://www.kaggle.com/competitions/playground-series-s4e1 (aceita *Late Submission*).

## Técnicas comparadas (mesmo protocolo para todas)

| # | Técnica | Família | Script |
|---|---------|---------|--------|
| 0 | Dummy (prior) e regra da idade | baselines | `scripts/s02_baseline.py` |
| 1 | Regressão Logística com splines | modelo linear | `scripts/s03_logreg.py` |
| 2 | LightGBM | ensemble de árvores (boosting) | `scripts/s04_lightgbm.py` |
| 3 | Perceptron multicamadas (MLP) | rede neural | `scripts/s05_mlp.py` |
| 4 | Stacking das técnicas 1 a 3 | combinação (extra) | `scripts/s06_stacking.py` |

**Protocolo** (`src/data.py`, `src/evaluation.py`): holdout estratificado de 20% (semente 42),
mais validação cruzada estratificada de 5 folds no restante (dev), com os mesmos folds para todas
as técnicas. Os hiperparâmetros são ajustados só com a CV do dev. O holdout dá uma estimativa
independente, e o modelo final é re-treinado em dev+holdout para gerar a submissão. Todo
pré-processamento fica dentro de `Pipeline`, ajustado só nos dados de treino de cada fold.

## Como executar

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

**Dados** (não incluídos no repositório): aceite as regras do desafio no Kaggle e
1. coloque seu token da API em `~/.kaggle/kaggle.json` (Kaggle > Settings > API > Create New Token), ou
2. baixe manualmente `train.csv` e `test.csv` da aba *Data* e coloque-os em `data/`.

Execução completa, na ordem (rodar da raiz do projeto):

```bash
python run_all.py                       # s00 a s06 e s08 (cerca de 10 min numa CPU de 16 núcleos)
python -m scripts.s07_kaggle submit     # envia os 6 arquivos de submissions/ ao Kaggle
python -m scripts.s07_kaggle scores     # baixa as pontuações pública e privada
python -m scripts.s08_compare           # refaz a tabela e os gráficos com as notas do Kaggle
```

Cada script também pode ser rodado sozinho (`python -m scripts.s03_logreg`, por exemplo), desde
que os anteriores já tenham sido executados. No Windows, se o console mostrar acentos errados,
use `set PYTHONIOENCODING=utf-8`.

## Estrutura

```
src/         config (caminhos, semente), dados/protocolo, pré-processadores, avaliação, MLP
scripts/     s00 download · s01 EDA · s02-s06 tentativas · s07 Kaggle · s08 comparação
outputs/     figures/ (PNG) · tables/ (CSV) · results/ (métricas JSON e predições .npy)
submissions/ os seis arquivos .csv enviados ao Kaggle
```

As pastas `outputs/` e `submissions/` trazem os resultados da execução usada no relatório, para
conferir os números sem rodar tudo de novo; executar o código recria as duas. A pasta `data/`
(train.csv e test.csv do desafio) não está no repositório.

## Resultados (ROC AUC)

| Técnica | Treino (CV) | Validação (CV) | Holdout | Kaggle público | Kaggle privado |
|---|---|---|---|---|---|
| Baseline Dummy | 0,5000 | 0,5000 | 0,5000 | 0,50000 | 0,50000 |
| Baseline regra da idade | 0,7507 | 0,7507 | 0,7493 | 0,74098 | 0,75401 |
| Regressão Logística | 0,8886 | 0,8831 | 0,8838 | 0,87869 | 0,88193 |
| LightGBM | 0,9047 | 0,8935 | 0,8945 | 0,88852 | 0,89263 |
| MLP | 0,8981 | 0,8910 | 0,8916 | 0,88620 | 0,89048 |
| Stacking | 0,8936 | 0,8936 | 0,8945 | 0,88853 | 0,89268 |

Os números completos ficam em `outputs/tables/comparacao.csv`, gerado por `s08_compare`.

## Código de terceiros
Nenhum notebook público foi copiado. O projeto usa apenas as bibliotecas listadas em `requirements.txt`.

## Reprodutibilidade
- Semente fixa (`SEED = 42`) na divisão, nos folds, nas buscas e nos modelos.
- Versões fixas em `requirements.txt` (Python 3.11).
- Todos os números do relatório são gerados pelo código em `outputs/results/*.json` e `outputs/tables/*.csv`.
