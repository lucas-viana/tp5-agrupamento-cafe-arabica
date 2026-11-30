"""Gera as tabelas e os gráficos finais a partir de resultados/experimentos.csv.

Execute experimento.py antes deste arquivo (ou use executar_tudo.py).
"""
import locale

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import chi2_contingency, kruskal

from experimento import (MAX_RUIDO, MIN_ARI, MIN_GRUPO, avaliar_teste, grade,
                         referencia_sem_grupos)
from preparacao import (ALTITUDE_MAX, ALTITUDE_MIN, FIGURAS, NUM_QUALIDADE,
                        RESULTADOS, carregar_bruto, carregar_e_limpar,
                        montar_preprocessador, separar)

TINTA, SUAVE, GRADE_COR, FUNDO = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
AZUL, LARANJA, AGUA, AMARELO, CINZA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#b9b8b2"
PERFIS = {"A": "Destaque sensorial", "B": "Padrão consistente",
          "C": "Com quakers", "D": "Atenção à qualidade"}
CORES = {"A": AZUL, "B": LARANJA, "C": AGUA, "D": AMARELO}
ROTULOS = {"Flavor": "Sabor", "Aroma": "Aroma", "Aftertaste": "Retrogosto",
           "Acidity": "Acidez", "Body": "Corpo", "Balance": "Equilíbrio",
           "Cupper.Points": "Nota do avaliador", "Pontos_Perdidos": "Pontos perdidos",
           "Moisture": "Umidade", "Log_Defeitos_Cat1": "Defeitos cat. 1 (log)",
           "Log_Defeitos_Cat2": "Defeitos cat. 2 (log)", "Log_Quakers": "Quakers (log)"}
REP = {"qualidade": "Qualidade (12 variáveis)", "qualidade_pca": "Qualidade + PCA",
       "completa": "Completa (com origem)"}

try:  # vírgula decimal nos eixos, quando o sistema tiver o idioma instalado
    locale.setlocale(locale.LC_NUMERIC, "pt_BR.UTF-8")
    plt.rcParams["axes.formatter.use_locale"] = True
except locale.Error:
    pass

plt.rcParams.update({
    "figure.facecolor": FUNDO, "axes.facecolor": FUNDO, "savefig.facecolor": FUNDO,
    "text.color": TINTA, "axes.labelcolor": SUAVE, "xtick.color": SUAVE,
    "ytick.color": SUAVE, "axes.edgecolor": GRADE_COR, "axes.grid": True,
    "grid.color": GRADE_COR, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 11,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def salvar(fig, nome):
    fig.savefig(FIGURAS / nome, dpi=160, bbox_inches="tight")
    plt.close(fig)


def csv(df, nome, indice=False):
    df.to_csv(RESULTADOS / nome, index=indice, encoding="utf-8-sig")


def reajustar(tabela, ident, treino, objetos):
    """Refaz a configuração `ident` (as sementes são fixas: o resultado é o mesmo)."""
    linha = tabela.loc[tabela.id == ident].iloc[0]
    X = montar_preprocessador(linha.representacao).fit_transform(treino)
    for alg, desc, modelo in grade(X):
        if alg == linha.algoritmo and desc == linha.configuracao:
            objetos[ident] = (modelo, modelo.fit_predict(X))
            return linha
    raise LookupError(ident)


def representante(t_alg):
    """Melhor configuração do algoritmo e a situação dela perante a regra de escolha."""
    for filtro, situacao in ((t_alg.elegivel_comercial, "Elegível"),
                             (t_alg.valida & (t_alg.grupos >= 3), "Válida, mas instável")):
        if filtro.any():
            return t_alg[filtro].nlargest(1, "silhueta").iloc[0], situacao
    quase = t_alg[(t_alg.grupos >= 2) & (t_alg.ruido <= MAX_RUIDO)]
    return (quase.nlargest(1, "menor_grupo").iloc[0],
            "Inválida (a mais próxima de cumprir a regra)")


def comparar_algoritmos(t, treino, teste, objetos):
    linhas = []
    for alg in ("K-Means", "GMM", "Hierárquico", "DBSCAN"):
        escolhida, situacao = representante(t[t.algoritmo == alg])
        linha = reajustar(t, escolhida.id, treino, objetos)
        _, m = avaliar_teste(linha, objetos, treino, teste)
        linhas.append({"algoritmo": alg, "situacao": situacao,
                       **linha.drop(labels=["algoritmo"]).to_dict(), **m})
    return pd.DataFrame(linhas)


def sensibilidade(t):
    """A vencedora mudaria com outros limites? (sempre com k >= 3 e ruído <= 20%)"""
    linhas = []
    for minimo in (0.03, 0.05, 0.10):
        for ari in (0.40, 0.60, 0.80):
            f = t[(t.grupos >= 3) & (t.ruido <= MAX_RUIDO)
                  & (t.menor_grupo >= minimo) & (t.ari_medio >= ari)]
            v = f.nlargest(1, "silhueta").iloc[0] if len(f) else None
            linhas.append({"menor_grupo_min": minimo, "ari_min": ari, "candidatas": len(f),
                           "vencedora": "nenhuma" if v is None else
                           f"{v.algoritmo} | {v.representacao} | {v.configuracao}",
                           "silhueta": np.nan if v is None else v.silhueta,
                           "ari_medio": np.nan if v is None else v.ari_medio})
    return pd.DataFrame(linhas)


def nomear(treino, rotulos):
    """Associa cada número de grupo a um perfil, por critérios objetivos no treino."""
    m = treino.assign(g=rotulos).groupby("g")[["Total.Cup.Points", "Quakers"]].mean()
    c = m["Quakers"].idxmax()
    resto = m.drop(index=c)["Total.Cup.Points"].sort_values(ascending=False)
    return {resto.index[0]: "A", resto.index[1]: "B", c: "C", resto.index[2]: "D"}


def perfilar(treino, teste):
    todos = pd.concat([treino.assign(conjunto="treino"), teste.assign(conjunto="teste")])
    total = len(todos)

    def resumo(g):
        return pd.Series({
            "lotes": len(g), "pct_lotes": len(g) / total * 100,
            "pct_treino": (g.conjunto == "treino").sum() / len(treino) * 100,
            "pct_teste": (g.conjunto == "teste").sum() / len(teste) * 100,
            "nota_media": g["Total.Cup.Points"].mean(),
            "nota_media_treino": g.loc[g.conjunto == "treino", "Total.Cup.Points"].mean(),
            "nota_media_teste": g.loc[g.conjunto == "teste", "Total.Cup.Points"].mean(),
            "pct_acima_80": (g["Total.Cup.Points"] > 80).mean() * 100,
            "sabor_medio": g["Flavor"].mean(),
            "pct_com_defeito_cat1": (g["Category.One.Defects"] > 0).mean() * 100,
            "pct_mais_de_5_defeitos_cat2": (g["Category.Two.Defects"] > 5).mean() * 100,
            "quakers_medio": g["Quakers"].mean(),
            "pct_com_quakers": (g["Quakers"] > 0).mean() * 100,
            "pct_com_pontos_perdidos": (g["Pontos_Perdidos"] > 0).mean() * 100,
            "altitude_mediana_m": g["Altitude_m"].median(),
            "proprietarios": g["Owner"].nunique(), "paises": g["Country.of.Origin"].nunique(),
        })

    perfis = todos.groupby("perfil")[todos.columns.tolist()].apply(resumo)
    perfis.insert(0, "nome", perfis.index.map(PERFIS))
    return todos, perfis


def associacoes(todos):
    """Associação com variáveis de origem, que não entraram no modelo vencedor."""
    linhas, tabelas = [], {}
    for col, nome, minimo in (("Processing.Method", "Método de processamento", 20),
                              ("Country.of.Origin", "País", 20)):
        s = todos[col].fillna("Não informado")
        comuns = s.value_counts().loc[lambda x: x >= minimo].index
        tab = pd.crosstab(s.where(s.isin(comuns), "Demais"), todos.perfil)
        chi = chi2_contingency(tab).statistic
        linhas.append({"variavel": nome, "medida": "V de Cramér", "n": int(tab.values.sum()),
                       "valor": np.sqrt(chi / (tab.values.sum() * (min(tab.shape) - 1)))})
        pct = tab.div(tab.sum(axis=1), axis=0) * 100
        tabelas[col] = pct.assign(n=tab.sum(axis=1))
    alt = todos.dropna(subset=["Altitude_m"])
    h = kruskal(*[g["Altitude_m"] for _, g in alt.groupby("perfil")]).statistic
    linhas.append({"variavel": "Altitude", "medida": "Épsilon² (Kruskal-Wallis)",
                   "n": len(alt), "valor": h / (len(alt) - 1)})
    return pd.DataFrame(linhas), tabelas


def alertas_fisicos(todos):
    """Números usados nas recomendações: alertas físicos e concentração por proprietário."""
    acima = todos["Total.Cup.Points"] > 80
    cat1 = todos["Category.One.Defects"] > 0
    cat2 = todos["Category.Two.Defects"] > 5
    quakers = todos["Quakers"] > 0
    algum = cat1 | cat2 | quakers
    c_brasil = todos[(todos["Country.of.Origin"] == "Brazil") & (todos.perfil == "C")]
    return pd.DataFrame([
        ("Lotes acima de 80 pontos", acima.sum()),
        ("Acima de 80 com algum alerta físico", (acima & algum).sum()),
        ("% dos lotes acima de 80 com algum alerta", (acima & algum).sum() / acima.sum() * 100),
        ("Acima de 80 com defeito da categoria 1", (acima & cat1).sum()),
        ("Acima de 80 com mais de 5 defeitos da categoria 2", (acima & cat2).sum()),
        ("Acima de 80 com quakers", (acima & quakers).sum()),
        ("Lotes com quakers", quakers.sum()),
        ("Lotes com quakers no perfil C", (quakers & (todos.perfil == "C")).sum()),
        ("Lotes do Brasil no perfil C", len(c_brasil)),
        ("Proprietários desses lotes", c_brasil["Owner"].nunique()),
        ("Lotes do maior proprietário entre eles", c_brasil["Owner"].value_counts().max()),
    ], columns=["indicador", "valor"])


# ------------------------------------------------------------------ gráficos

def fig_diagnostico(bruto):
    problemas = pd.Series({
        "Cor do grão": bruto["Color"].isna().mean(),
        "Umidade = 0": (bruto["Moisture"] == 0).mean(),
        "Altitude ausente": bruto["altitude_mean_meters"].isna().mean(),
        "Variedade": bruto["Variety"].isna().mean(),
        "Processamento": bruto["Processing.Method"].isna().mean(),
    }).sort_values() * 100
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"wspace": 0.32})
    a.barh(problemas.index, problemas.values, color=AZUL, height=0.55)
    for i, v in enumerate(problemas.values):
        a.text(v + 0.4, i, f"{v:.1f}%".replace(".", ","), va="center")
    a.set(title="Dados ausentes ou inválidos", xlabel="% dos 1.311 lotes",
          xlim=(0, problemas.max() * 1.2))
    a.grid(axis="y", visible=False)
    alt = bruto["altitude_mean_meters"].dropna()
    b.axvspan(ALTITUDE_MIN, ALTITUDE_MAX, color=AZUL, alpha=0.12, lw=0)
    b.hist(alt, bins=np.logspace(0, np.log10(2e5), 45), color=AZUL, rwidth=0.9)
    b.set_xscale("log")
    b.set_ylim(0, b.get_ylim()[1] * 1.15)
    b.text(np.sqrt(ALTITUDE_MIN * ALTITUDE_MAX), b.get_ylim()[1] * 0.93,
           "faixa aceita\n200–2.500 m", ha="center", va="top", color=SUAVE, fontsize=10)
    b.annotate("190.164 m", (190164, 2), (30000, b.get_ylim()[1] * 0.35), color=TINTA,
               ha="center", arrowprops={"arrowstyle": "-", "color": SUAVE})
    b.set(title="Altitude registrada na base", xlabel="Altitude em metros (escala log)",
          ylabel="Lotes")
    b.grid(axis="x", visible=False)
    salvar(fig, "fig1_diagnostico.png")


def fig_correlacao(treino):
    c = treino[NUM_QUALIDADE].corr()
    nomes = [ROTULOS[n] for n in c.columns]
    mapa = LinearSegmentedColormap.from_list("div", ["#c43d3c", "#f0efec", "#1c5cab"])
    fig, ax = plt.subplots(figsize=(9, 7.4))
    im = ax.imshow(c, cmap=mapa, vmin=-1, vmax=1)
    ax.set_xticks(range(len(nomes)), nomes, rotation=45, ha="right")
    ax.set_yticks(range(len(nomes)), nomes)
    ax.grid(False)
    for i in range(len(nomes)):
        for j in range(len(nomes)):
            v = round(c.iat[i, j], 2) + 0.0
            ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.65 else TINTA)
    ax.set_title("Correlação entre as variáveis (treino)")
    fig.colorbar(im, ax=ax, shrink=0.75, label="Correlação de Pearson")
    salvar(fig, "fig2_correlacao.png")


def fig_silhueta_ari(t, vencedora):
    fig, eixos = plt.subplots(1, 4, figsize=(14, 4.4), sharex=True, sharey=True,
                              gridspec_kw={"wspace": 0.08})
    for ax, alg in zip(eixos, ("K-Means", "GMM", "Hierárquico", "DBSCAN")):
        d = t[(t.algoritmo == alg) & t.silhueta.notna()]
        inv, val = d[~d.valida], d[d.valida]
        ax.axvline(MIN_ARI, color=SUAVE, lw=1)
        ax.scatter(inv.ari_medio, inv.silhueta, s=36, facecolors="none", edgecolors="#8b8a84",
                   linewidths=1.2, label="Não cumpre o tamanho mínimo ou o limite de ruído")
        ax.scatter(val.ari_medio, val.silhueta, s=42, color=AZUL, edgecolors=FUNDO,
                   linewidths=1, label="Cumpre os dois limites")
        if alg == vencedora.algoritmo:
            ax.scatter(vencedora.ari_medio, vencedora.silhueta, s=240, marker="*",
                       color=LARANJA, edgecolors=FUNDO, linewidths=1, zorder=5,
                       label="Escolhida (k ≥ 3)")
        ax.set(title=alg, xlabel="Estabilidade (ARI médio)")
    eixos[0].set_ylabel("Silhueta (espaço comum)")
    eixos[0].text(MIN_ARI - 0.02, eixos[0].get_ylim()[1] * 0.97, "mínimo\n0,60", ha="right",
                  va="top", color=SUAVE, fontsize=9)
    h, r = eixos[0].get_legend_handles_labels()
    fig.legend(h, r, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.1))
    salvar(fig, "fig3_silhueta_x_estabilidade.png")


def fig_kmeans(t):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"wspace": 0.22})
    for (rep, nome), cor, marca in zip(REP.items(), (AZUL, LARANJA, AGUA), ("o", "s", "^")):
        d = t[(t.algoritmo == "K-Means") & (t.representacao == rep)].sort_values("grupos")
        for ax, col in ((a, "silhueta"), (b, "ari_medio")):
            ax.plot(d.grupos, d[col], color=cor, lw=2, marker=marca, ms=7,
                    markeredgecolor=FUNDO, label=nome)
    a.set(title="Separação: silhueta", xlabel="Número de grupos (k)", ylabel="Silhueta")
    b.set(title="Estabilidade: ARI médio", xlabel="Número de grupos (k)", ylabel="ARI médio",
          ylim=(0.5, 1.0))
    b.axhline(MIN_ARI, color=SUAVE, lw=1)
    b.text(8, MIN_ARI - 0.008, "mínimo 0,60", ha="right", va="top", color=SUAVE, fontsize=9)
    h, r = a.get_legend_handles_labels()
    fig.legend(h, r, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.1))
    salvar(fig, "fig4_kmeans_k.png")


def fig_referencia(casos):
    fig, eixos = plt.subplots(1, len(casos), figsize=(12, 3.9), sharex=True, sharey=True,
                              gridspec_kw={"wspace": 0.08})
    faixas = np.linspace(0.12, 0.28, 41)
    for ax, (titulo, obs, nulas) in zip(eixos, casos):
        ax.hist(nulas, bins=faixas, color=CINZA, rwidth=0.9,
                label="100 bases artificiais sem grupos")
        ax.axvline(obs, color=LARANJA, lw=2.5, label="Nossos dados")
        ax.set(title=titulo, xlabel="Silhueta (espaço do modelo)")
        ax.set_ylim(0, 40)
        ax.text(obs - 0.002, 38, f"{obs:.3f}".replace(".", ","), ha="right", va="top",
                color=TINTA, fontweight="bold")
        ax.grid(axis="x", visible=False)
    eixos[0].set_ylabel("Bases artificiais")
    h, r = eixos[0].get_legend_handles_labels()
    fig.legend(h, r, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.12))
    salvar(fig, "fig5_referencia_sem_grupos.png")


def fig_perfis(treino, X_comum):
    z = (pd.DataFrame(X_comum, columns=NUM_QUALIDADE, index=treino.index)
         .assign(perfil=treino.perfil).groupby("perfil").mean())
    mapa = LinearSegmentedColormap.from_list("div", ["#c43d3c", "#f0efec", "#1c5cab"])
    fig, ax = plt.subplots(figsize=(13, 4.2))
    im = ax.imshow(z, cmap=mapa, vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(z.shape[1]), [ROTULOS[c] for c in z.columns], rotation=35, ha="right")
    ax.set_yticks(range(len(z)), [f"{p} · {PERFIS[p]}" for p in z.index])
    ax.grid(False)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            v = round(z.iat[i, j], 1) + 0.0
            ax.text(j, i, f"{v:+.1f}".replace(".", ","), ha="center", va="center", fontsize=10,
                    color="white" if abs(v) > 1.2 else TINTA)
    ax.set_title("Perfil médio de cada grupo, em desvios-padrão da média do treino")
    fig.colorbar(im, ax=ax, pad=0.015, label="Desvios-padrão", extend="both")
    salvar(fig, "fig6_perfis.png")
    return z


def fig_pca(treino, pca_X):
    fig, eixos = plt.subplots(1, 4, figsize=(14, 4), sharex=True, sharey=True,
                              gridspec_kw={"wspace": 0.06})
    for ax, (p, nome) in zip(eixos, PERFIS.items()):
        m = (treino.perfil == p).to_numpy()
        ax.scatter(pca_X[~m, 0], pca_X[~m, 1], s=9, color="#d5d4ce", linewidths=0)
        ax.scatter(pca_X[m, 0], pca_X[m, 1], s=16, color=CORES[p], linewidths=0)
        ax.set(title=f"{p} · {nome}", xlabel="Componente 1")
    eixos[0].set_ylabel("Componente 2")
    salvar(fig, "fig7_grupos_pca.png")


def fig_paises(tab):
    d = tab.drop(index=["Demais", "Não informado"], errors="ignore")
    d = d[d.n >= 40].sort_values("A")
    nomes = {"Brazil": "Brasil", "Colombia": "Colômbia", "Ethiopia": "Etiópia",
             "Mexico": "México", "Tanzania, United Republic Of": "Tanzânia",
             "United States (Hawaii)": "EUA (Havaí)"}
    fig, ax = plt.subplots(figsize=(11, 5.2))
    esquerda = np.zeros(len(d))
    for p, nome in PERFIS.items():
        v = d[p].to_numpy()
        ax.barh(range(len(d)), v, left=esquerda, color=CORES[p], edgecolor=FUNDO,
                linewidth=2, height=0.68, label=f"{p} · {nome}")
        for i, valor in enumerate(v):
            if valor >= 9:
                ax.text(esquerda[i] + valor / 2, i, f"{valor:.0f}%", ha="center",
                        va="center", color=TINTA, fontsize=9)
        esquerda += v
    ax.set_yticks(range(len(d)), [f"{nomes.get(i, i)} (n = {int(n)})"
                                  for i, n in zip(d.index, d.n)])
    ax.set(xlim=(0, 100), xlabel="% dos lotes do país",
           title="Perfis nos países com 40 lotes ou mais")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=4, frameon=False)
    salvar(fig, "fig8_paises.png")


def main():
    FIGURAS.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(RESULTADOS / "experimentos.csv", encoding="utf-8-sig")
    dados, _ = carregar_e_limpar()
    treino, teste = separar(dados)
    objetos = {}

    comparacao = comparar_algoritmos(t, treino, teste, objetos)
    csv(comparacao, "comparacao_algoritmos.csv")
    csv(sensibilidade(t), "sensibilidade_regra.csv")

    # Uma mesma quantidade de grupos (k = 4) para comparar apenas a configuração.
    k4 = t[t.configuracao.str.startswith("k=4")]
    csv(k4.sort_values(["algoritmo", "representacao", "configuracao"]), "configuracoes_k4.csv")

    vencedora = t[t.elegivel_comercial].nlargest(1, "silhueta").iloc[0]
    reajustar(t, vencedora.id, treino, objetos)
    rot_teste, _ = avaliar_teste(vencedora, objetos, treino, teste)
    rot_treino = objetos[vencedora.id][1]
    nomes = nomear(treino, rot_treino)
    treino["perfil"] = [nomes[g] for g in rot_treino]
    teste["perfil"] = [nomes[g] for g in rot_teste]

    todos, perfis = perfilar(treino, teste)
    csv(perfis, "perfis.csv", indice=True)
    csv(alertas_fisicos(todos), "alertas_fisicos.csv")
    assoc, tabelas = associacoes(todos)
    csv(assoc, "associacoes_origem.csv")
    csv(tabelas["Processing.Method"], "perfis_por_processamento.csv", indice=True)
    csv(tabelas["Country.of.Origin"], "perfis_por_pais.csv", indice=True)
    csv(todos[["conjunto", "perfil", "Country.of.Origin", "Processing.Method",
               "Total.Cup.Points", "Quakers", "Category.One.Defects",
               "Category.Two.Defects"]], "lotes_com_perfil.csv", indice=True)

    # Referência sem grupos: compara k = 2 e o k escolhido, na mesma representação.
    k2 = t[(t.algoritmo == "K-Means") & (t.representacao == vencedora.representacao)
           & (t.grupos == 2)].iloc[0]
    reajustar(t, k2.id, treino, objetos)
    casos, linhas = [], []
    for nome, linha in (("K-Means, k = 2", k2),
                        (f"K-Means, k = {vencedora.grupos} (escolhido)", vencedora)):
        obs, nulas = referencia_sem_grupos(linha, objetos, treino)
        casos.append((nome, obs, nulas))
        linhas.append({"modelo": nome, "silhueta_observada": obs, "nula_media": nulas.mean(),
                       "nula_p95": np.percentile(nulas, 95), "nula_max": nulas.max(),
                       "nulas_maiores_ou_iguais": int((nulas >= obs).sum())})
    csv(pd.DataFrame(linhas), "referencia_sem_grupos.csv")

    X_comum = montar_preprocessador("qualidade").fit_transform(treino)
    pipe_pca = montar_preprocessador("qualidade_pca").fit(treino)
    pca = pipe_pca.named_steps["pca"]
    csv(pd.DataFrame({"componente": range(1, pca.n_components_ + 1),
                      "variancia": pca.explained_variance_ratio_,
                      "acumulada": pca.explained_variance_ratio_.cumsum()}), "pca.csv")

    fig_diagnostico(carregar_bruto())
    fig_correlacao(treino)
    fig_silhueta_ari(t, vencedora)
    fig_kmeans(t)
    fig_referencia(casos)
    z = fig_perfis(treino, X_comum)
    csv(z.round(3), "perfis_padronizados.csv", indice=True)
    fig_pca(treino, pipe_pca.transform(treino))
    fig_paises(tabelas["Country.of.Origin"])

    print(f"Vencedora (k >= 3): {vencedora.algoritmo} | {vencedora.representacao} | "
          f"{vencedora.configuracao}")
    print(f"Limites: menor grupo >= {MIN_GRUPO:.0%}, ruído <= {MAX_RUIDO:.0%}, "
          f"ARI >= {MIN_ARI}")
    print(perfis[["nome", "lotes", "nota_media", "pct_acima_80", "pct_com_quakers"]]
          .round(2).to_string())
    print("Tabelas em resultados/ e gráficos em resultados/figuras/")


if __name__ == "__main__":
    main()
