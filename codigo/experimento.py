"""Compara quatro algoritmos de agrupamento, com ajuste de hiperparâmetros.

Regra de escolha (fixada ANTES de calcular estabilidade e teste):
  1. válida   : pelo menos 2 grupos, menor grupo >= 5% do treino, ruído <= 20%;
  2. estável  : ARI médio >= 0,60 em 20 reamostragens de 80% do treino;
  3. vencedora: maior silhueta, medida no MESMO espaço para todas as configurações.
Para uso comercial exige-se também k >= 3 (pelo menos três destinos de lote).
O conjunto de teste só é usado depois da escolha.
"""
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

from preparacao import (RESULTADOS, SEMENTE, carregar_e_limpar,
                        montar_preprocessador, separar)

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPRESENTACOES = ["qualidade", "qualidade_pca", "completa"]
FAIXA_K = range(2, 9)
N_REAMOSTRAS, FRACAO = 20, 0.80
MIN_GRUPO, MAX_RUIDO, MIN_ARI = 0.05, 0.20, 0.60


def grade(X):
    """Gera (algoritmo, descrição, modelo). Para o DBSCAN, eps vem da curva k-distância."""
    for k in FAIXA_K:
        yield "K-Means", f"k={k}", KMeans(k, n_init=20, random_state=SEMENTE)
    for lig in ("ward", "complete", "average"):
        for k in FAIXA_K:
            yield ("Hierárquico", f"k={k}; ligação={lig}",
                   AgglomerativeClustering(k, linkage=lig))
    for cov in ("full", "tied", "diag"):
        for k in FAIXA_K:
            yield ("GMM", f"k={k}; covariância={cov}",
                   GaussianMixture(k, covariance_type=cov, n_init=5,
                                   reg_covar=1e-3, random_state=SEMENTE))
    for m in (5, 10, 20):
        # kneighbors(X) conta o próprio ponto, como min_samples no DBSCAN.
        dist = NearestNeighbors(n_neighbors=m).fit(X).kneighbors(X)[0][:, -1]
        for p in (50, 75, 90, 95):
            eps = float(np.percentile(dist, p))
            yield ("DBSCAN", f"eps={eps:.2f} (P{p}); min_samples={m}",
                   DBSCAN(eps=eps, min_samples=m))


def medir(X, rotulos):
    """Métricas internas; o ruído do DBSCAN (-1) fica fora das distâncias."""
    ok = rotulos >= 0
    n_grupos = len(set(rotulos[ok]))
    r = {"grupos": n_grupos, "ruido": float((~ok).mean()),
         "menor_grupo": (np.unique(rotulos[ok], return_counts=True)[1].min() / len(rotulos)
                         if n_grupos else 0.0),
         "silhueta": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    if 2 <= n_grupos < ok.sum():
        r["silhueta"] = silhouette_score(X[ok], rotulos[ok])
        r["davies_bouldin"] = davies_bouldin_score(X[ok], rotulos[ok])
        r["calinski_harabasz"] = calinski_harabasz_score(X[ok], rotulos[ok])
    return r


def estabilidade(treino, representacao, modelo, referencia):
    """ARI entre o agrupamento completo e o refeito (com todo o pipeline) em subamostras."""
    rng = np.random.default_rng(SEMENTE)
    n, aris = len(treino), []
    for _ in range(N_REAMOSTRAS):
        idx = np.sort(rng.choice(n, int(FRACAO * n), replace=False))
        sub = treino.iloc[idx]
        Xs = montar_preprocessador(representacao).fit_transform(sub)
        aris.append(adjusted_rand_score(referencia[idx], clone(modelo).fit_predict(Xs)))
    return float(np.mean(aris)), float(np.std(aris))


def atribuir(modelo, X_tr, rot_tr, X_te):
    """Atribui lotes novos sem reajustar o modelo."""
    if hasattr(modelo, "predict"):               # K-Means e GMM
        return modelo.predict(X_te)
    if isinstance(modelo, DBSCAN):               # ponto central mais próximo, até eps
        centrais = modelo.core_sample_indices_
        if len(centrais) == 0:
            return np.full(len(X_te), -1)
        d, i = NearestNeighbors(n_neighbors=1).fit(X_tr[centrais]).kneighbors(X_te)
        return np.where(d[:, 0] <= modelo.eps, rot_tr[centrais][i[:, 0]], -1)
    grupos = np.unique(rot_tr)                   # hierárquico: centroide mais próximo
    cent = np.vstack([X_tr[rot_tr == g].mean(axis=0) for g in grupos])
    return grupos[((X_te[:, None, :] - cent[None]) ** 2).sum(axis=2).argmin(axis=1)]


def avaliar_configuracao(treino, X, X_comum, rep, alg, desc, modelo):
    """Ajusta uma configuração no treino, mede sua qualidade e sua estabilidade."""
    t0 = time.perf_counter()
    rot = modelo.fit_predict(X)
    tempo = time.perf_counter() - t0
    ari, dp = estabilidade(treino, rep, modelo, rot)
    linha = {"algoritmo": alg, "representacao": rep, "configuracao": desc,
             **medir(X_comum, rot), "ari_medio": ari, "ari_dp": dp, "tempo_s": tempo,
             "bic": modelo.bic(X) if isinstance(modelo, GaussianMixture) else np.nan}
    return linha, modelo, rot


def rodar_grade(treino):
    X_comum = montar_preprocessador("qualidade").fit_transform(treino)
    linhas, objetos = [], {}
    for rep in REPRESENTACOES:
        X = montar_preprocessador(rep).fit_transform(treino)
        # Configurações independentes: rodam em paralelo, sem mudar as sementes.
        saidas = Parallel(n_jobs=-1)(
            delayed(avaliar_configuracao)(treino, X, X_comum, rep, *config)
            for config in grade(X))
        for linha, modelo, rot in saidas:
            ident = len(linhas)
            linhas.append({"id": ident, **linha})
            objetos[ident] = (modelo, rot)
        print(f"  representação {rep}: {X.shape[1]} dimensões, concluída", flush=True)
    t = pd.DataFrame(linhas)
    t["valida"] = ((t.grupos >= 2) & (t.menor_grupo >= MIN_GRUPO)
                   & (t.ruido <= MAX_RUIDO) & t.silhueta.notna())
    t["estavel"] = t.ari_medio >= MIN_ARI
    t["elegivel"] = t.valida & t.estavel
    t["elegivel_comercial"] = t.elegivel & (t.grupos >= 3)
    return t, objetos


def avaliar_teste(linha, objetos, treino, teste):
    """Mede no teste uma configuração já escolhida no treino."""
    prep = montar_preprocessador(linha.representacao).fit(treino)
    comum = montar_preprocessador("qualidade").fit(treino)
    modelo, rot_tr = objetos[linha.id]
    rot_te = atribuir(modelo, prep.transform(treino), rot_tr, prep.transform(teste))
    m = medir(comum.transform(teste), rot_te)
    return rot_te, {f"teste_{k}": v for k, v in m.items()}


def referencia_sem_grupos(linha, objetos, treino, repeticoes=100):
    """Silhueta esperada em dados normais com a mesma covariância, mas sem grupos."""
    X = montar_preprocessador(linha.representacao).fit_transform(treino)
    modelo, rot = objetos[linha.id]
    rng = np.random.default_rng(SEMENTE)
    media, cov = X.mean(axis=0), np.cov(X, rowvar=False)
    nulas = []
    for _ in range(repeticoes):
        Z = rng.multivariate_normal(media, cov, size=len(X))
        r = clone(modelo).fit_predict(Z)
        nulas.append(medir(Z, r)["silhueta"])
    return medir(X, rot)["silhueta"], np.array(nulas)


def main():
    RESULTADOS.mkdir(exist_ok=True)
    dados, regras = carregar_e_limpar()
    regras.to_csv(RESULTADOS / "regras_limpeza.csv", index=False, encoding="utf-8-sig")
    treino, teste = separar(dados)
    print(f"Treino: {len(treino)} lotes | Teste: {len(teste)} lotes", flush=True)
    tabela, objetos = rodar_grade(treino)
    tabela.to_csv(RESULTADOS / "experimentos.csv", index=False, encoding="utf-8-sig")

    print(f"\n{len(tabela)} configurações | válidas: {tabela.valida.sum()} | "
          f"elegíveis: {tabela.elegivel.sum()} | comerciais: {tabela.elegivel_comercial.sum()}")
    cols = ["id", "algoritmo", "representacao", "configuracao", "grupos", "ruido",
            "menor_grupo", "silhueta", "davies_bouldin", "calinski_harabasz",
            "ari_medio", "valida", "estavel"]
    print("\nMaiores silhuetas SEM restrições:")
    print(tabela.nlargest(5, "silhueta")[cols].round(3).to_string(index=False))
    for filtro in ("valida", "elegivel", "elegivel_comercial"):
        print(f"\nMelhor por algoritmo, filtro = {filtro}:")
        f = tabela[tabela[filtro]]
        print(f.sort_values("silhueta", ascending=False).groupby("algoritmo").head(1)
              [cols].round(3).to_string(index=False) if len(f) else "nenhuma")
    return dados, treino, teste, tabela, objetos


if __name__ == "__main__":
    main()
