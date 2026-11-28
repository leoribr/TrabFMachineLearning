"""Baselines de referência, avaliados pelo mesmo protocolo:
 - Dummy (prevê a prior para todos): AUC = 0,5 por construção.
 - Regra simples: usar só a idade (o atributo mais discriminativo na EDA) como escore.
Se uma técnica não superar claramente a regra da idade, há algo errado (ex.: alvo trocado)."""
from sklearn.dummy import DummyClassifier

from src.data import get_split
from src.evaluation import SingleFeatureScorer, run_attempt

if __name__ == "__main__":
    X_dev, y_dev, X_hold, y_hold, X_test, ids, folds = get_split()
    run_attempt("baseline_dummy", "Baseline Dummy (prior)", DummyClassifier(strategy="prior"),
                X_dev, y_dev, X_hold, y_hold, X_test, ids, folds)
    run_attempt("baseline_idade", "Baseline: regra da idade", SingleFeatureScorer("Age"),
                X_dev, y_dev, X_hold, y_hold, X_test, ids, folds)
