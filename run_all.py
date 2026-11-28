"""Executa todo o pipeline na ordem. Uso: python run_all.py"""
import subprocess
import sys

STEPS = ["s00_download", "s01_eda", "s02_baseline", "s03_logreg", "s04_lightgbm",
         "s05_mlp", "s06_stacking", "s08_compare"]

if __name__ == "__main__":
    for s in STEPS:
        print(f"\n===== {s} =====", flush=True)
        subprocess.run([sys.executable, "-m", f"scripts.{s}"], check=True)
    print("\nPronto. Envie as submissões (python -m scripts.s07_kaggle submit), depois rode\n"
          "python -m scripts.s07_kaggle scores e python -m scripts.s08_compare de novo.")
