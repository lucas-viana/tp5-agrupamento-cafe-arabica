"""Carga, limpeza e pré-processamento da base de café arábica (CQI).

Duas etapas com papéis diferentes:
  1. carregar_e_limpar(): regras FIXAS, definidas por conhecimento do domínio.
     Não calculam nenhuma estatística, portanto não podem causar vazamento.
  2. montar_preprocessador(): tudo que APRENDE algo dos dados (mediana, percentis,
     média, desvio, categorias, PCA). É ajustado somente no conjunto de treino.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEMENTE = 42
RAIZ = Path(__file__).resolve().parents[1]
ARQUIVO = RAIZ / "dados" / "arabica_data_cleaned.csv"
RESULTADOS = RAIZ / "resultados"
FIGURAS = RESULTADOS / "figuras"

ALTITUDE_MIN, ALTITUDE_MAX = 200, 2500  # faixa plausível (m) adotada no trabalho

SENSORIAIS = ["Aroma", "Flavor", "Aftertaste", "Acidity", "Body", "Balance",
              "Cupper.Points"]
TETO = ["Uniformity", "Clean.Cup", "Sweetness"]  # quase sempre nota 10
NUM_QUALIDADE = SENSORIAIS + ["Pontos_Perdidos", "Moisture", "Log_Defeitos_Cat1",
                              "Log_Defeitos_Cat2", "Log_Quakers"]
NUM_ORIGEM = ["Altitude_m"]
CATEGORICAS = ["Processing.Method"]


def carregar_bruto():
    return pd.read_csv(ARQUIVO, index_col=0)


def carregar_e_limpar():
    """Aplica as regras fixas e devolve (dados limpos, registro das regras)."""
    df = carregar_bruto()
    log = [("Lotes na base original", len(df))]

    zerado = df[SENSORIAIS + TETO].sum(axis=1) == 0
    log.append(("Lotes removidos: todas as notas zeradas", int(zerado.sum())))
    df = df.loc[~zerado].copy()

    umid0 = df["Moisture"] == 0
    log.append(("Umidade = 0 tratada como ausente", int(umid0.sum())))
    df.loc[umid0, "Moisture"] = np.nan

    alt = df["altitude_mean_meters"]
    fora = alt.notna() & ~alt.between(ALTITUDE_MIN, ALTITUDE_MAX)
    log.append((f"Altitude fora de {ALTITUDE_MIN}-{ALTITUDE_MAX} m tratada como ausente",
                int(fora.sum())))
    log.append(("Altitude já ausente na base", int(alt.isna().sum())))
    df["Altitude_m"] = alt.mask(fora)

    # Atributos com teto em 10: somados como "pontos perdidos" (0 = xícara perfeita).
    df["Pontos_Perdidos"] = (30 - df[TETO].sum(axis=1)).clip(lower=0)
    # Contagens muito assimétricas: log(1+x) reduz a cauda sem apagar o zero.
    df["Log_Defeitos_Cat1"] = np.log1p(df["Category.One.Defects"])
    df["Log_Defeitos_Cat2"] = np.log1p(df["Category.Two.Defects"])
    df["Log_Quakers"] = np.log1p(df["Quakers"])

    log.append(("Lotes após a limpeza", len(df)))
    return df, pd.DataFrame(log, columns=["Regra", "Quantidade"])


def separar(df, partes=5):
    """Reserva cerca de 1/5 dos lotes para teste.

    - Lotes do mesmo proprietário (Owner) ficam todos do mesmo lado.
    - A proporção dos países é preservada tanto quanto possível. O país é usado
      apenas para dividir os dados; não entra nos modelos.
    """
    grupos = df["Owner"].copy()
    sem = grupos.isna()
    grupos.loc[sem] = ["sem_dono_" + str(i) for i in df.index[sem]]
    pais = df["Country.of.Origin"].fillna("Outros")
    frequentes = pais.value_counts().loc[lambda s: s >= 40].index
    estrato = pais.where(pais.isin(frequentes), "Outros")
    corte = StratifiedGroupKFold(n_splits=partes, shuffle=True, random_state=SEMENTE)
    i_tr, i_te = next(corte.split(df, y=estrato, groups=grupos))
    return df.iloc[i_tr].copy(), df.iloc[i_te].copy()


class Winsorizador(BaseEstimator, TransformerMixin):
    """Limita cada coluna aos percentis aprendidos no treino (padrão: 1% e 99%)."""

    def __init__(self, inferior=1, superior=99):
        self.inferior = inferior
        self.superior = superior

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.min_ = np.nanpercentile(X, self.inferior, axis=0)
        self.max_ = np.nanpercentile(X, self.superior, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.min_, self.max_)

    def get_feature_names_out(self, nomes=None):
        return np.asarray(nomes, dtype=object)


def _numerico():
    return Pipeline([
        ("imputar", SimpleImputer(strategy="median")),
        ("winsorizar", Winsorizador()),
        ("padronizar", StandardScaler()),
    ])


def montar_preprocessador(representacao):
    """Representações comparadas:
      qualidade      -> 12 variáveis sensoriais e físicas
      qualidade_pca  -> as mesmas 12, reduzidas por PCA (90% da variância)
      completa       -> as 12 + altitude + método de processamento (one-hot)
    """
    if representacao in ("qualidade", "qualidade_pca"):
        ct = ColumnTransformer([("num", _numerico(), NUM_QUALIDADE)],
                               verbose_feature_names_out=False)
    elif representacao == "completa":
        cat = Pipeline([
            ("imputar", SimpleImputer(strategy="constant", fill_value="Não informado")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        ct = ColumnTransformer([
            ("num", _numerico(), NUM_QUALIDADE + NUM_ORIGEM),
            ("cat", cat, CATEGORICAS),
        ], verbose_feature_names_out=False)
    else:
        raise ValueError(representacao)
    etapas = [("colunas", ct)]
    if representacao == "qualidade_pca":
        etapas.append(("pca", PCA(n_components=0.90, svd_solver="full")))
    return Pipeline(etapas)
