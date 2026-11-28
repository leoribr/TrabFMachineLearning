"""Pré-processadores (sempre dentro de Pipeline: ajustados apenas nos dados de treino
de cada fold, evitando vazamento de escala/codificação da validação)."""
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (OneHotEncoder, OrdinalEncoder, SplineTransformer,
                                   StandardScaler, TargetEncoder)

from .config import BINARY, CATEGORICAL, HIGH_CARD, NUMERIC, SEED

BIN = BINARY + ["BalanceZero"]


def _surname_encoder():
    # TargetEncoder do scikit-learn usa "cross fitting" interno em fit_transform,
    # então a codificação de cada linha de treino não usa o próprio alvo.
    return TargetEncoder(target_type="binary", random_state=SEED)


def linear_preprocessor(use_splines: bool = True, n_knots: int = 5):
    """Modelo linear: splines nos numéricos permitem efeitos não lineares
    (ex.: churn sobe e depois cai com a idade) mantendo o modelo linear nos parâmetros."""
    num = (make_pipeline(SplineTransformer(n_knots=n_knots, degree=3), StandardScaler())
           if use_splines else StandardScaler())
    return ColumnTransformer([
        ("num", num, NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), CATEGORICAL),
        ("bin", "passthrough", BIN),
        ("sur", make_pipeline(_surname_encoder(), StandardScaler()), HIGH_CARD),
    ], verbose_feature_names_out=False)


def tree_preprocessor():
    """Árvores não precisam de escala; categorias viram códigos ordinais."""
    return ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
        ("bin", "passthrough", BIN),
        ("sur", _surname_encoder(), HIGH_CARD),
    ], verbose_feature_names_out=False).set_output(transform="pandas")


def mlp_preprocessor():
    """Redes neurais exigem entradas em escala comparável -> padronização + one-hot."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), CATEGORICAL),
        ("bin", "passthrough", BIN),
        ("sur", make_pipeline(_surname_encoder(), StandardScaler()), HIGH_CARD),
    ], verbose_feature_names_out=False)
