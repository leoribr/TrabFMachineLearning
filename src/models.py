"""MLP com early stopping pela LOG LOSS de validação.

Motivação (observada no desenvolvimento): o early stopping nativo do MLPClassifier
monitora a ACURÁCIA da validação interna. Com ~21% de churn, a acurácia fica praticamente
constante (perto de prever sempre "ficou") e o treino parava cedo demais. A log loss é
sensível à qualidade das probabilidades, que é o que a AUC avalia (ordenação).

A validação interna é separada do conjunto de TREINO recebido em fit(), portanto não usa
dados de validação/holdout externos.
"""
import copy

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier


class EarlyStoppingMLP(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden_layer_sizes=(64, 32), alpha=1e-4, learning_rate_init=1e-3,
                 batch_size=512, max_epochs=150, patience=10, validation_fraction=0.1,
                 random_state=42):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32); y = np.asarray(y)
        Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=self.validation_fraction,
                                              stratify=y, random_state=self.random_state)
        net = MLPClassifier(hidden_layer_sizes=self.hidden_layer_sizes, alpha=self.alpha,
                            learning_rate_init=self.learning_rate_init,
                            batch_size=self.batch_size, random_state=self.random_state)
        rng = np.random.RandomState(self.random_state)
        self.train_loss_curve_, self.val_loss_curve_ = [], []
        self.train_auc_curve_, self.val_auc_curve_ = [], []  # apenas registro (não afeta o treino)
        best, best_state, wait = np.inf, None, 0
        for ep in range(self.max_epochs):
            idx = rng.permutation(len(ytr))
            net.partial_fit(Xtr[idx], ytr[idx], classes=np.array([0, 1]))  # 1 época
            ptr, pva = net.predict_proba(Xtr)[:, 1], net.predict_proba(Xva)[:, 1]
            self.train_loss_curve_.append(log_loss(ytr, ptr))
            self.train_auc_curve_.append(roc_auc_score(ytr, ptr))
            self.val_auc_curve_.append(roc_auc_score(yva, pva))
            vl = log_loss(yva, pva)
            self.val_loss_curve_.append(vl)
            if vl < best - 1e-5:
                best, wait = vl, 0
                best_state = (copy.deepcopy(net.coefs_), copy.deepcopy(net.intercepts_))
                self.best_epoch_ = ep + 1
            else:
                wait += 1
                if wait >= self.patience:
                    break
        net.coefs_, net.intercepts_ = best_state  # restaura os pesos da melhor época
        self.net_ = net
        self.classes_ = net.classes_
        self.n_epochs_ = len(self.val_loss_curve_)
        return self

    def predict_proba(self, X):
        return self.net_.predict_proba(np.asarray(X, dtype=np.float32))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
