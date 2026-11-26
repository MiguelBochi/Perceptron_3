
"""
PÓS-PROCESSAMENTO DOS RESULTADOS DO PERCEPTRON

Este arquivo:
1. Lê o histórico de treinamento gerado pelo programa em C.
2. Lê as métricas de classificação.
3. Lê as previsões realizadas pelo Perceptron.
4. Gera gráficos da evolução do treinamento.
5. Gera a matriz de confusão.
6. Gera gráficos das bases sintéticas.

Dependências:
    pip install pandas numpy matplotlib
"""

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURAÇÕES
# ============================================================

PASTA_PROJETO = Path(__file__).resolve().parent

PASTA_RESULTADOS = PASTA_PROJETO / "resultados"

PASTA_DADOS = PASTA_PROJETO / "data" / "processados"

PASTA_GRAFICOS = PASTA_PROJETO / "graficos"

PASTA_GRAFICOS.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. FUNÇÃO PARA VERIFICAR ARQUIVOS
# ============================================================

def verificar_arquivo(caminho):

    """
    Verifica se determinado arquivo existe.
    """

    if not caminho.exists():

        print(f"Arquivo não encontrado: {caminho}")

        return False

    return True


# ============================================================
# 3. GRÁFICO DO HISTÓRICO DE TREINAMENTO
# ============================================================

def gerar_grafico_historico():

    """
    Lê history.csv e gera um gráfico da taxa de erro
    ao longo das épocas de treinamento.
    """

    arquivo = PASTA_RESULTADOS / "history.csv"

    if not verificar_arquivo(arquivo):
        return

    dados = pd.read_csv(arquivo)

    # Verifica se as colunas necessárias existem.
    colunas_necessarias = ["epoch", "error_rate"]

    for coluna in colunas_necessarias:

        if coluna not in dados.columns:

            print(f"Coluna '{coluna}' não encontrada no histórico.")

            return

    plt.figure(figsize=(10, 5))

    plt.plot(
        dados["epoch"],
        dados["error_rate"],
        marker="o",
        markersize=3,
        label="Taxa de erro"
    )

    plt.title("Evolução do erro durante o treinamento")

    plt.xlabel("Épocas")

    plt.ylabel("Taxa de erro")

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        PASTA_GRAFICOS / "historico_treinamento.png",
        dpi=300
    )

    plt.close()

    print("Gráfico do histórico gerado.")


# ============================================================
# 4. GRÁFICO DAS MÉTRICAS
# ============================================================

def gerar_grafico_metricas():

    """
    Lê metrics.csv e gera um gráfico comparando:

        Accuracy
        Precision
        Recall
        F1-score

    Formato esperado:
        metric,value
        accuracy,0.95
        precision,0.94
        recall,0.96
        f1_score,0.95
    """

    arquivo = PASTA_RESULTADOS / "metrics.csv"

    if not verificar_arquivo(arquivo):
        return

    dados = pd.read_csv(arquivo)

    if not {"metric", "value"}.issubset(dados.columns):

        print(
            "Formato de metrics.csv diferente do esperado. "
            "Esperado: metric,value"
        )

        return

    # Converte os valores para números.
    dados["value"] = pd.to_numeric(
        dados["value"],
        errors="coerce"
    )

    dados = dados.dropna(subset=["value"])

    if dados.empty:
        print("Não existem métricas numéricas para mostrar.")
        return

    plt.figure(figsize=(9, 5))

    plt.bar(
        dados["metric"],
        dados["value"]
    )

    plt.title("Desempenho do Perceptron")

    plt.xlabel("Métricas")

    plt.ylabel("Valor")

    plt.ylim(0, 1)

    plt.grid(axis="y")

    plt.tight_layout()

    plt.savefig(
        PASTA_GRAFICOS / "metricas.png",
        dpi=300
    )

    plt.close()

    print("Gráfico das métricas gerado.")


# ============================================================
# 5. MATRIZ DE CONFUSÃO
# ============================================================

def gerar_matriz_confusao():

    """
    Lê predictions.csv e calcula a matriz de confusão.

    Formato esperado:
        real,predicted

    Classes:
        -1 = classe negativa
        +1 = classe positiva
    """

    arquivo = PASTA_RESULTADOS / "predictions.csv"

    if not verificar_arquivo(arquivo):
        return

    dados = pd.read_csv(arquivo)

    if not {"real", "predicted"}.issubset(dados.columns):

        print("Colunas real e predicted não encontradas.")

        return

    y_real = dados["real"].to_numpy()

    y_previsto = dados["predicted"].to_numpy()

    # Calcula os quatro componentes da matriz.
    vp = np.sum((y_real == 1) & (y_previsto == 1))

    vn = np.sum((y_real == -1) & (y_previsto == -1))

    fp = np.sum((y_real == -1) & (y_previsto == 1))

    fn = np.sum((y_real == 1) & (y_previsto == -1))

    matriz = np.array([
        [vn, fp],
        [fn, vp]
    ])

    print("\nMatriz de confusão:")

    print(matriz)

    print(f"\nVerdadeiros positivos: {vp}")
    print(f"Verdadeiros negativos: {vn}")
    print(f"Falsos positivos:      {fp}")
    print(f"Falsos negativos:      {fn}")

    # Desenha a matriz.
    plt.figure(figsize=(6, 5))

    plt.imshow(matriz)

    plt.title("Matriz de confusão")

    plt.xlabel("Classe prevista")

    plt.ylabel("Classe real")

    plt.xticks(
        [0, 1],
        ["-1", "+1"]
    )

    plt.yticks(
        [0, 1],
        ["-1", "+1"]
    )

    # Mostra os valores dentro das células.
    for i in range(2):

        for j in range(2):

            plt.text(
                j,
                i,
                str(matriz[i, j]),
                ha="center",
                va="center"
            )

    plt.colorbar()

    plt.tight_layout()

    plt.savefig(
        PASTA_GRAFICOS / "matriz_confusao.png",
        dpi=300
    )

    plt.close()

    print("Matriz de confusão gerada.")


# ============================================================
# 6. GRÁFICO DAS BASES SINTÉTICAS
# ============================================================

def gerar_grafico_base(nome):

    """
    Mostra os pontos de uma base sintética 2D.

    As cores representam as classes:
        -1 = negativa
        +1 = positiva

    A função utiliza o conjunto de treinamento.
    """

    arquivo = PASTA_DADOS / f"{nome}_train.csv"

    if not verificar_arquivo(arquivo):
        return

    dados = pd.read_csv(arquivo)

    # Verifica se a base possui exatamente dois atributos.
    if dados.shape[1] != 3:

        print(
            f"A base {nome} não possui exatamente "
            "dois atributos. Gráfico ignorado."
        )

        return

    # Separa atributos e classes.
    X = dados.iloc[:, 1:3]

    y = dados.iloc[:, 0]

    plt.figure(figsize=(7, 6))

    # Desenha os pontos da classe negativa.
    plt.scatter(
        X.loc[y == -1].iloc[:, 0],
        X.loc[y == -1].iloc[:, 1],
        label="Classe -1"
    )

    # Desenha os pontos da classe positiva.
    plt.scatter(
        X.loc[y == 1].iloc[:, 0],
        X.loc[y == 1].iloc[:, 1],
        label="Classe +1"
    )

    plt.title(f"Distribuição da base {nome}")

    plt.xlabel("Atributo 1")

    plt.ylabel("Atributo 2")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        PASTA_GRAFICOS / f"base_{nome}.png",
        dpi=300
    )

    plt.close()

    print(f"Gráfico da base {nome} gerado.")


# ============================================================
# 7. EXECUÇÃO PRINCIPAL
# ============================================================

def main():

    print("====================================")
    print("SISTEMA DE PÓS-PROCESSAMENTO")
    print("====================================")

    gerar_grafico_historico()

    gerar_grafico_metricas()

    gerar_matriz_confusao()

    gerar_grafico_base("separavel")

    gerar_grafico_base("xor")

    print("\n====================================")
    print("PÓS-PROCESSAMENTO CONCLUÍDO!")
    print("====================================")

    print(f"\nGráficos salvos em: {PASTA_GRAFICOS}")


if __name__ == "__main__":
    main()
