
"""
PRE-PROCESSAMENTO DAS BASES DE DADOS

Este arquivo:
1. Baixa a base Mushroom da UCI.
2. Converte os atributos categóricos em atributos numéricos (One-Hot Encoding).
3. Divide a base em treinamento (80%) e teste (20%).
4. Gera uma base sintética linearmente separável.
5. Gera uma base sintética não linearmente separável (XOR).
6. Salva os arquivos CSV compatíveis com o programa em C.

Dependências:
    pip install pandas numpy scikit-learn
"""

from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split


# ============================================================
# 1. CONFIGURAÇÕES GERAIS
# ============================================================

# Diretório onde este script está localizado.
PASTA_PROJETO = Path(__file__).resolve().parent

# Pastas para organizar os arquivos.
PASTA_DADOS = PASTA_PROJETO / "data"
PASTA_ORIGINAL = PASTA_DADOS / "original"
PASTA_PROCESSADOS = PASTA_DADOS / "processados"

# Cria as pastas caso ainda não existam.
PASTA_ORIGINAL.mkdir(parents=True, exist_ok=True)
PASTA_PROCESSADOS.mkdir(parents=True, exist_ok=True)

# Endereço oficial da base Mushroom na UCI.
URL_MUSHROOM = (
    "https://archive.ics.uci.edu/static/public/73/mushroom.zip"
)

ARQUIVO_ZIP = PASTA_ORIGINAL / "mushroom.zip"
ARQUIVO_MUSHROOM = PASTA_ORIGINAL / "agaricus-lepiota.data"

# Semente para que os resultados aleatórios possam ser reproduzidos.
SEMENTE = 42


# ============================================================
# 2. FUNÇÃO PARA BAIXAR A BASE MUSHROOM
# ============================================================

def baixar_mushroom():

    """
    Baixa o arquivo ZIP da base Mushroom e extrai o CSV original.

    Se o arquivo já existir, não realiza o download novamente.
    """

    if not ARQUIVO_MUSHROOM.exists():

        if not ARQUIVO_ZIP.exists():

            print("Baixando a base Mushroom da UCI...")

            urlretrieve(URL_MUSHROOM, ARQUIVO_ZIP)

        print("Extraindo os arquivos...")

        with ZipFile(ARQUIVO_ZIP, "r") as arquivo_zip:

            arquivo_zip.extractall(PASTA_ORIGINAL)

    if not ARQUIVO_MUSHROOM.exists():

        raise FileNotFoundError(
            "Não foi possível encontrar agaricus-lepiota.data. "
            "Verifique o conteúdo do ZIP baixado."
        )

    print("Base Mushroom encontrada com sucesso!")


# ============================================================
# 3. FUNÇÃO PARA SALVAR OS ARQUIVOS CSV
# ============================================================

def salvar_divisao(X_treino, X_teste, y_treino, y_teste, nome):

    """
    Salva os conjuntos de treinamento e teste.

    A primeira coluna será sempre a classe:
        -1 = classe negativa
        +1 = classe positiva

    As demais colunas serão os atributos numéricos.
    """

    # Converte os dados em DataFrames.
    treino = pd.DataFrame(X_treino)
    teste = pd.DataFrame(X_teste)

    # Insere a classe como primeira coluna.
    treino.insert(0, "classe", np.asarray(y_treino, dtype=int))
    teste.insert(0, "classe", np.asarray(y_teste, dtype=int))

    # Define os caminhos dos arquivos.
    arquivo_treino = PASTA_PROCESSADOS / f"{nome}_train.csv"
    arquivo_teste = PASTA_PROCESSADOS / f"{nome}_test.csv"

    # Salva sem o índice do Pandas.
    treino.to_csv(arquivo_treino, index=False)
    teste.to_csv(arquivo_teste, index=False)

    print(f"\nArquivos gerados para {nome}:")
    print(f"Treinamento: {arquivo_treino}")
    print(f"Teste:       {arquivo_teste}")

    print(f"Amostras de treinamento: {len(treino)}")
    print(f"Amostras de teste:       {len(teste)}")
    print(f"Quantidade de atributos: {treino.shape[1] - 1}")


# ============================================================
# 4. PRÉ-PROCESSAMENTO DA BASE MUSHROOM
# ============================================================

def preparar_mushroom():

    """
    Lê e prepara a base Mushroom.

    A base original possui:
        - 8124 amostras.
        - 1 coluna de classe.
        - 22 atributos categóricos.

    A classe original:
        p = venenoso
        e = comestível

    Conversão:
        p = -1
        e = +1
    """

    print("\n====================================")
    print("PREPARANDO A BASE MUSHROOM")
    print("====================================")

    baixar_mushroom()

    # Nomes das 23 colunas da base original.
    colunas = [
        "class",
        "cap-shape",
        "cap-surface",
        "cap-color",
        "bruises",
        "odor",
        "gill-attachment",
        "gill-spacing",
        "gill-size",
        "gill-color",
        "stalk-shape",
        "stalk-root",
        "stalk-surface-above-ring",
        "stalk-surface-below-ring",
        "stalk-color-above-ring",
        "stalk-color-below-ring",
        "veil-type",
        "veil-color",
        "ring-number",
        "ring-type",
        "spore-print-color",
        "population",
        "habitat"
    ]

    # Lê o arquivo original.
    # O caractere '?' será tratado como uma categoria válida.
    dados = pd.read_csv(
        ARQUIVO_MUSHROOM,
        header=None,
        names=colunas,
        dtype=str,
        keep_default_na=False
    )

    print("Dimensões originais:", dados.shape)

    # Separa a classe dos atributos.
    y = dados["class"].map({
        "p": -1,
        "e": 1
    })

    # Verifica se todas as classes foram convertidas.
    if y.isna().any():
        raise ValueError("A base contém classes desconhecidas.")

    X = dados.drop(columns=["class"])

    # Divide antes de realizar o One-Hot Encoding.
    # Isso evita que informações do conjunto de teste
    # sejam utilizadas para definir as categorias do treino.
    X_treino_original, X_teste_original, y_treino, y_teste = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=SEMENTE,
            stratify=y
        )
    )

    # Converte atributos categóricos em colunas numéricas.
    X_treino = pd.get_dummies(
        X_treino_original,
        dtype=int
    )

    X_teste = pd.get_dummies(
        X_teste_original,
        dtype=int
    )

    # Garante que o conjunto de teste tenha exatamente
    # as mesmas colunas e na mesma ordem do conjunto de treino.
    # Categorias desconhecidas no teste recebem valor zero.
    X_teste = X_teste.reindex(
        columns=X_treino.columns,
        fill_value=0
    )

    # Remove atributos constantes no treinamento.
    # Eles não ajudam o Perceptron a diferenciar as classes.
    colunas_variaveis = X_treino.columns[
        X_treino.nunique() > 1
    ]

    X_treino = X_treino[colunas_variaveis]
    X_teste = X_teste[colunas_variaveis]

    # Salva os arquivos.
    salvar_divisao(
        X_treino,
        X_teste,
        y_treino,
        y_teste,
        "mushroom"
    )

    print("\nDistribuição das classes no treinamento:")
    print(y_treino.value_counts())

    print("\nDistribuição das classes no teste:")
    print(y_teste.value_counts())


# ============================================================
# 5. BASE SINTÉTICA LINEARMENTE SEPARÁVEL
# ============================================================

def preparar_separavel():

    """
    Cria uma base 2D linearmente separável.

    Serão criados dois grupos:

        Classe -1:
            x1 entre -2 e -1

        Classe +1:
            x1 entre 1 e 2

    A fronteira de decisão ideal é:

        x1 = 0

    Portanto, existe uma reta que separa perfeitamente
    as duas classes.
    """

    print("\n====================================")
    print("CRIANDO BASE LINEARMENTE SEPARÁVEL")
    print("====================================")

    rng = np.random.default_rng(SEMENTE)

    quantidade = 200

    # Grupo negativo.
    X_negativo = np.column_stack([
        rng.uniform(-2, -1, quantidade),
        rng.uniform(-1, 1, quantidade)
    ])

    # Grupo positivo.
    X_positivo = np.column_stack([
        rng.uniform(1, 2, quantidade),
        rng.uniform(-1, 1, quantidade)
    ])

    # Junta os dois grupos.
    X = np.vstack([
        X_negativo,
        X_positivo
    ])

    # Define os rótulos.
    y = np.concatenate([
        np.full(quantidade, -1),
        np.full(quantidade, 1)
    ])

    # Divide em treino e teste.
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=SEMENTE,
        stratify=y
    )

    salvar_divisao(
        X_treino,
        X_teste,
        y_treino,
        y_teste,
        "separavel"
    )


# ============================================================
# 6. BASE SINTÉTICA NÃO LINEARMENTE SEPARÁVEL (XOR)
# ============================================================

def preparar_xor():

    """
    Cria uma base que representa o problema XOR.

    Regra:

        x1 e x2 com o mesmo sinal:
            classe +1

        x1 e x2 com sinais diferentes:
            classe -1

    Não existe uma única reta capaz de separar
    perfeitamente as duas classes.
    """

    print("\n====================================")
    print("CRIANDO BASE XOR")
    print("====================================")

    rng = np.random.default_rng(SEMENTE)

    quantidade = 400

    # Gera pontos aleatórios em duas dimensões.
    X = rng.uniform(
        low=-1,
        high=1,
        size=(quantidade, 2)
    )

    # Calcula a classe usando a regra XOR.
    y = np.where(
        X[:, 0] * X[:, 1] >= 0,
        1,
        -1
    )

    # Divide em treino e teste.
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=SEMENTE,
        stratify=y
    )

    salvar_divisao(
        X_treino,
        X_teste,
        y_treino,
        y_teste,
        "xor"
    )


# ============================================================
# 7. EXECUÇÃO PRINCIPAL
# ============================================================

def main():

    print("====================================")
    print("SISTEMA DE PRÉ-PROCESSAMENTO")
    print("====================================")

    preparar_mushroom()

    preparar_separavel()

    preparar_xor()

    print("\n====================================")
    print("PRÉ-PROCESSAMENTO CONCLUÍDO!")
    print("====================================")


if __name__ == "__main__":
    main()
