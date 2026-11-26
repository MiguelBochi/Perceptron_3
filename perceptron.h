
#ifndef PERCEPTRON_H
#define PERCEPTRON_H

/*
 * Estrutura que representa uma rede Perceptron
 * de uma única camada.
 */
typedef struct {

    // Quantidade de entradas da rede.
    int n_features;

    // Vetor de pesos sinápticos.
    double *weights;

    // Bias (termo de polarização).
    double bias;

    // Taxa de aprendizado.
    double learning_rate;

    // Quantidade máxima de épocas de treinamento.
    int epochs;

} Perceptron;


/*
 * Inicializa a estrutura do Perceptron.
 *
 * n_features: quantidade de atributos de entrada.
 * learning_rate: taxa de aprendizado.
 * epochs: quantidade máxima de épocas.
 *
 * Retorna 1 se a inicialização for bem-sucedida.
 * Retorna 0 se ocorrer algum erro.
 */
int perceptron_init(
    Perceptron *p,
    int n_features,
    double learning_rate,
    int epochs
);


/*
 * Libera a memória utilizada pelos pesos.
 */
void perceptron_free(Perceptron *p);


/*
 * Treina a rede Perceptron.
 *
 * X: matriz contendo os atributos de entrada.
 * y: vetor contendo as classes esperadas.
 * n_samples: quantidade de amostras.
 * history_path: caminho do arquivo CSV do histórico.
 */
void perceptron_train(
    Perceptron *p,
    double **X,
    const int *y,
    int n_samples,
    const char *history_path
);


/*
 * Realiza a classificação de uma única amostra.
 *
 * x: vetor de atributos da amostra.
 *
 * Retorna:
 * +1 para a classe positiva.
 * -1 para a classe negativa.
 */
int perceptron_predict(
    const Perceptron *p,
    const double *x
);


/*
 * Salva os pesos e o bias aprendidos em arquivo.
 */
int perceptron_save(
    const Perceptron *p,
    const char *path
);

#endif
