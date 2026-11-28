"""Baixa os dados do desafio via API do Kaggle.

Pré-requisitos: aceitar as regras em https://www.kaggle.com/competitions/playground-series-s4e1/rules
e ter o token da API (kaggle.json em ~/.kaggle/ ou variáveis KAGGLE_USERNAME/KAGGLE_KEY).
Alternativa manual: baixe train.csv, test.csv e sample_submission.csv na aba Data e
coloque-os na pasta data/.
"""
import zipfile

from src.config import COMPETITION, DATA

if __name__ == "__main__":
    if (DATA / "train.csv").exists():
        print("Dados já presentes em", DATA)
    else:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        api.competition_download_files(COMPETITION, path=str(DATA), quiet=False)
        with zipfile.ZipFile(DATA / f"{COMPETITION}.zip") as z:
            z.extractall(DATA)
        print("Arquivos:", sorted(p.name for p in DATA.iterdir()))
