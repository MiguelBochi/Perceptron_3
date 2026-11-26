
#ifndef DATASET_H
#define DATASET_H

/*
 * Estrutura responsável por armazenar
 * um conjunto de dados na memória.
 */
typedef struct {

    // Quantidade de amostras do conjunto.
    int n_samples;

    // Quantidade de atributos de cada amostra.
    int n_features;

    /*
     * Matriz de atributos.
     *
     * Cada linha representa uma amostra.
     * Cada coluna representa um atributo.
     *
     * Exemplo:
     *
     * X[0] = primeira amostra.
     * X[1] = segunda amostra.
     *
     */
    double **X;

    /*
     * Vetor de classes esperadas.
     *
     * Cada posição corresponde à classe
     * da amostra na mesma posição de X.
     *
     * Utilizamos:
     * +1 = classe positiva.
     * -1 = classe negativa.
     */
    int *y;

} Dataset;


/*
 * Lê um arquivo CSV e armazena seus dados
 * na estrutura Dataset.
 *
 * path: caminho do arquivo CSV.
 * data: estrutura que receberá os dados.
 *
 * Retorno:
 * 1 = sucesso.
 * 0 = erro.
 */
int dataset_load_csv(
    const char *path,
    Dataset *data
);


/*
 * Libera toda a memória alocada
 * durante a leitura do conjunto de dados.
 */
void dataset_free(
    Dataset *data
);

#endif
