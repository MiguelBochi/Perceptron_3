# Projeto Perceptron — Classificação Binária

## 1. Sobre o projeto

Este projeto implementa uma Rede Neural Artificial do tipo **Perceptron de uma camada**, utilizando a linguagem C.

O objetivo é estudar o funcionamento do algoritmo de aprendizado supervisionado para classificação binária, avaliando seu desempenho em bases de dados com diferentes características.

O projeto utiliza Python para o pré-processamento das bases de dados e para o pós-processamento dos resultados, enquanto o treinamento e a classificação são implementados em C.

### Bases de dados utilizadas

O projeto trabalha com três bases:

1. **Mushroom:** base real da UCI Machine Learning Repository, contendo informações sobre cogumelos comestíveis e venenosos.
2. **Separável:** base sintética bidimensional, cujas classes podem ser separadas por uma reta.
3. **XOR:** base sintética bidimensional, não linearmente separável, utilizada para demonstrar uma limitação do Perceptron de uma camada.

## 2. Estrutura do projeto

```text
projeto-perceptron/
│
├── Makefile
├── README.md
│
├── main.c
├── perceptron.c
├── perceptron.h
├── dataset.c
├── dataset.h
│
├── preprocessamento.py
├── posprocessamento.py
│
├── data/
│   ├── original/
│   └── processados/
│
├── resultados/
│   ├── separavel/
│   ├── xor/
│   └── mushroom/
│
└── graficos/
```

### Descrição dos arquivos

| Arquivo | Função |
|---|---|
| `main.c` | Programa principal e avaliação do modelo |
| `perceptron.c` | Implementação do algoritmo Perceptron |
| `perceptron.h` | Declarações e estrutura do Perceptron |
| `dataset.c` | Leitura dos arquivos CSV |
| `dataset.h` | Estrutura e funções de manipulação dos dados |
| `preprocessamento.py` | Preparação e divisão das bases |
| `posprocessamento.py` | Geração dos gráficos e análise dos resultados |
| `Makefile` | Automação da compilação e execução |

## 3. Requisitos

Antes de executar o projeto, é necessário instalar:

- GCC
- GNU Make
- Python 3
- Bibliotecas Python: Pandas, NumPy, Matplotlib e Scikit-learn.

### Linux — Instalação das ferramentas

Em distribuições baseadas em Ubuntu ou Debian:

```bash
sudo apt update
sudo apt install build-essential python3 python3-pip python3-venv
```

Verifique as instalações:

```bash
gcc --version
make --version
python3 --version
```

## 4. Preparação do ambiente Python

Entre na pasta principal do projeto:

```bash
cd projeto-perceptron
```

Crie um ambiente virtual:

```bash
python3 -m venv .venv
```

Ative o ambiente:

```bash
source .venv/bin/activate
```

Instale as dependências:

```bash
pip install pandas numpy matplotlib scikit-learn
```

Para desativar o ambiente virtual posteriormente:

```bash
deactivate
```

## 5. Pré-processamento das bases

O pré-processamento é responsável por transformar os dados originais em arquivos CSV que podem ser utilizados pelo programa em C.

Execute:

```bash
make pastas
```

Em seguida:

```bash
make preprocessamento
```

O script realiza as seguintes operações:

- Download da base Mushroom na UCI.
- Leitura dos atributos categóricos.
- Conversão dos atributos utilizando One-Hot Encoding.
- Conversão das classes para -1 e +1.
- Divisão estratificada em 80% para treinamento e 20% para teste.
- Geração das bases sintéticas separável e XOR.
- Exportação dos arquivos CSV.

### Arquivos gerados

```text
data/processados/
│
├── mushroom_train.csv
├── mushroom_test.csv
│
├── separavel_train.csv
├── separavel_test.csv
│
├── xor_train.csv
└── xor_test.csv
```

**Importante:** os arquivos CSV possuem a classe na primeira coluna e os atributos numéricos nas colunas seguintes.

## 6. Compilação do programa em C

Para compilar o projeto, execute:

```bash
make
```

O comando utiliza o GCC para compilar:

- `main.c`
- `perceptron.c`
- `dataset.c`

O executável gerado será:

```text
perceptron
```

Para compilar novamente após alterações no código:

```bash
make clean
make
```

## 7. Execução dos experimentos

Antes de executar os experimentos, certifique-se de que o pré-processamento foi realizado.

### 7.1. Base linearmente separável

Execute:

```bash
make separavel
```

Ou diretamente:

```bash
./perceptron data/processados/separavel_train.csv data/processados/separavel_test.csv
```

Esse experimento verifica se o Perceptron consegue aprender uma fronteira linear capaz de separar as duas classes.

### 7.2. Base XOR

Execute:

```bash
make xor
```

Ou diretamente:

```bash
./perceptron data/processados/xor_train.csv data/processados/xor_test.csv
```

Esse experimento demonstra a limitação do Perceptron de uma camada, pois o problema XOR não é linearmente separável.

### 7.3. Base Mushroom

Execute:

```bash
make mushroom
```

Ou diretamente:

```bash
./perceptron data/processados/mushroom_train.csv data/processados/mushroom_test.csv
```

Esse experimento utiliza uma base real e multidimensional para avaliar o desempenho do algoritmo em um problema de classificação binária.

### 7.4. Executar todos os experimentos

Para executar as três bases em sequência e guardar os resultados de cada uma:

```bash
make experimentos
```

Os resultados serão organizados em:

```text
resultados/
│
├── separavel/
│   ├── history.csv
│   ├── metrics.csv
│   └── predictions.csv
│
├── xor/
│   ├── history.csv
│   ├── metrics.csv
│   └── predictions.csv
│
└── mushroom/
    ├── history.csv
    ├── metrics.csv
    └── predictions.csv
```

## 8. Parâmetros de treinamento

O programa permite informar a taxa de aprendizado e a quantidade de épocas pela linha de comando.

Formato:

```bash
./perceptron arquivo_treino.csv arquivo_teste.csv taxa_aprendizado epocas
```

Exemplo:

```bash
./perceptron data/processados/mushroom_train.csv data/processados/mushroom_test.csv 0.01 100
```

Nesse exemplo:

- Taxa de aprendizado: `0.01`
- Quantidade máxima de épocas: `100`

Caso os parâmetros não sejam informados, o programa utiliza os valores padrão definidos no `main.c`.

## 9. Pós-processamento e gráficos

Após executar um experimento, os arquivos gerados pelo programa C ficam na pasta `resultados/`.

Para gerar os gráficos:

```bash
make posprocessamento
```

O script Python utiliza os arquivos CSV para produzir:

- Gráfico da evolução da taxa de erro.
- Gráfico comparativo das métricas.
- Matriz de confusão.
- Gráfico da base separável.
- Gráfico da base XOR.

Os gráficos são salvos na pasta:

```text
graficos/
```

### Gerar gráficos de um experimento específico

O programa C utiliza os mesmos nomes de arquivos para todos os experimentos. O comando `make experimentos` guarda cópias em subpastas.

Como o pós-processamento procura os CSVs diretamente em `resultados/`, para analisar um experimento específico, copie seus arquivos para a pasta principal de resultados.

Por exemplo, para analisar Mushroom:

```bash
cp resultados/mushroom/*.csv resultados/
make posprocessamento
```

Para analisar XOR:

```bash
cp resultados/xor/*.csv resultados/
make posprocessamento
```

Para analisar a base separável:

```bash
cp resultados/separavel/*.csv resultados/
make posprocessamento
```

## 10. Comandos disponíveis no Makefile

| Comando | Descrição |
|---|---|
| `make` | Compila o programa |
| `make pastas` | Cria as pastas necessárias |
| `make preprocessamento` | Executa o pré-processamento |
| `make separavel` | Executa a base separável |
| `make xor` | Executa a base XOR |
| `make mushroom` | Executa a base Mushroom |
| `make experimentos` | Executa todos os experimentos |
| `make posprocessamento` | Gera os gráficos |
| `make clean` | Remove o executável |
| `make clean-resultados` | Remove os CSVs da pasta principal de resultados e os PNGs dos gráficos |
| `make help` | Exibe a lista de comandos |

## 11. Fluxo completo de execução

Para executar o projeto desde o início, utilize a sequência:

```bash
# 1. Ativar o ambiente virtual
source .venv/bin/activate

# 2. Criar as pastas
make pastas

# 3. Preparar as bases
make preprocessamento

# 4. Compilar o programa
make

# 5. Executar os três experimentos
make experimentos

# 6. Copiar os resultados de Mushroom para análise
cp resultados/mushroom/*.csv resultados/

# 7. Gerar os gráficos
make posprocessamento
```

Após a execução, os resultados estarão disponíveis nas pastas `resultados/` e `graficos/`.

## 12. Métricas de avaliação

O projeto utiliza métricas de classificação binária para avaliar o desempenho do Perceptron.

| Métrica | Descrição |
|---|---|
| Accuracy | Proporção de classificações corretas |
| Precision | Proporção de previsões positivas que estavam corretas |
| Recall | Proporção de positivos reais identificados |
| F1-score | Média harmônica entre Precision e Recall |

Também é utilizada a matriz de confusão, que permite identificar:

- Verdadeiros positivos (VP).
- Verdadeiros negativos (VN).
- Falsos positivos (FP).
- Falsos negativos (FN).

## 13. Referências

UCI MACHINE LEARNING REPOSITORY. **Mushroom Dataset**. Disponível em:

https://archive.ics.uci.edu/dataset/73/mushroom

SCIKIT-LEARN. **Scikit-learn: Machine Learning in Python**. Disponível em:

https://scikit-learn.org/

PANDAS. **Pandas Documentation**. Disponível em:

https://pandas.pydata.org/docs/

MATPLOTLIB. **Matplotlib Documentation**. Disponível em:

https://matplotlib.org/stable/

---

**Projeto acadêmico — Implementação de Perceptron de uma camada em C.**