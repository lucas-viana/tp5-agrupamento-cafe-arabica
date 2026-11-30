# TP V - Agrupamento de lotes de café arábica

Trabalho Prático V de Tópicos Especiais em Computação
(IFSULDEMINAS - Campus Machado, 8º período de Sistemas de Informação).

**Integrantes:** Lucas, Aryane e Letícia

**Relatório completo:** [relatorio/Relatorio_TP5.pdf](relatorio/Relatorio_TP5.pdf)

## Problema

Quais perfis de qualidade existem entre os lotes de café, e que decisão cada perfil sugere
para uma cooperativa ou exportadora? A tarefa é de **agrupamento** (não supervisionada).
Comparamos K-Means, GMM, agrupamento hierárquico e DBSCAN em 183 configurações.

## Resultados

O **K-Means com PCA e k = 4** foi escolhido pela regra descrita no relatório. Ele teve
silhueta de 0,208 no treino e 0,197 no teste, com ARI médio de 0,840 em 20 reamostras.
A separação entre os grupos é fraca, e o GMM é uma alternativa próxima e mais estável.

| Perfil | Lotes | Nota média | Acima de 80 pontos | Com quakers |
| --- | ---: | ---: | ---: | ---: |
| A - Destaque sensorial | 424 | 84,35 | 98,6% | 1,4% |
| B - Padrão consistente | 618 | 81,98 | 96,9% | 0,3% |
| C - Com quakers (grãos imaturos) | 81 | 82,57 | 93,8% | 100% |
| D - Atenção à qualidade | 187 | 77,74 | 15,5% | 2,7% |

Dos 1.122 lotes acima de 80 pontos, 309 (27,5%) têm algum alerta físico: defeito da
categoria 1, mais de 5 defeitos da categoria 2 ou quakers. Por isso, recomendamos avaliar
a nota junto com a inspeção física.

![Perfil médio de cada grupo](resultados/figuras/fig6_perfis.png)

As limitações e a análise de sensibilidade da regra estão no relatório.

## Como executar

Testado com Python 3.14 no Windows. Na pasta deste arquivo:

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python codigo\executar_tudo.py

No Linux ou macOS, troque `.venv\Scripts\python` por `.venv/bin/python` e use `/` nos caminhos.

As sementes são fixas (42). Os tempos medidos variam de um computador para outro. Outras
versões das bibliotecas também podem causar pequenas diferenças nos resultados.

## Arquivos

| Caminho | Conteúdo |
| --- | --- |
| `dados/arabica_data_cleaned.csv` | Base original, sem alterações |
| `codigo/preparacao.py` | Limpeza, divisão treino/teste e pré-processamento |
| `codigo/experimento.py` | 183 configurações de 4 algoritmos, métricas e estabilidade |
| `codigo/analise.py` | Escolha final, teste, perfis, tabelas e gráficos |
| `codigo/executar_tudo.py` | Executa as etapas na ordem |
| `resultados/` | Tabelas em CSV e gráficos em `figuras/` |
| `relatorio/` | Relatório em PDF |

## Dados

Avaliações do Coffee Quality Institute, coletadas em janeiro de 2018 e publicadas em
https://github.com/jldbc/coffee-quality-database (licença MIT, Copyright (c) 2018 James LeDoux).
O texto da licença está em [dados/LICENSE](dados/LICENSE) e vale para a base de dados.

SHA-256 do arquivo usado:
`f99e588fcdd564e43a779a4b0f3870760018b1ffec7eab7f43db7bedf8f6d670`
