
#include "dataset.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>

/*
 * Define o tamanho maximo de uma linha do CSV.
 *
 * Esse tamanho permite trabalhar com bases
 * que possuem muitos atributos, como Mushroom.
 */
#define LINE_SIZE 1048576


/*
 * CONTA A QUANTIDADE DE COLUNAS
 *
 * Percorre uma linha do CSV e conta
 * quantas virgulas existem.
 *
 * Como cada virgula separa duas colunas,
 * o numero de colunas sera igual a virgulas + 1.
 */
static int count_columns(const char *line) {

    int count = 1;

    for (const char *p = line; *p; p++) {

        if (*p == ',') {
            count++;
        }
    }

    return count;
}


/*
 * LEITURA DO ARQUIVO CSV
 *
 * Abre o arquivo, identifica sua estrutura
 * e armazena os dados na memoria.
 *
 * Formato esperado:
 *
 * label,atributo1,atributo2,...
 *
 * Os dados precisam ser numericos.
 */
int dataset_load_csv(
    const char *path,
    Dataset *data
) {

    /*
     * Inicializa a estrutura.
     *
     * Isso evita que ponteiros contenham
     * valores desconhecidos.
     */
    if (data == NULL || path == NULL) {
        return 0;
    }

    data->n_samples = 0;
    data->n_features = 0;
    data->X = NULL;
    data->y = NULL;


    /*
     * ABERTURA DO ARQUIVO
     *
     * O modo "r" indica leitura.
     */
    FILE *fp = fopen(path, "r");

    if (fp == NULL) {

        printf("Erro ao abrir arquivo: %s\n", path);

        return 0;
    }


    /*
     * Aloca memoria temporaria para armazenar
     * cada linha lida do arquivo.
     */
    char *line = (char *) malloc(LINE_SIZE);

    if (line == NULL) {

        printf("Erro ao alocar memoria para leitura.\n");

        fclose(fp);

        return 0;
    }


    /*
     * LEITURA DO CABECALHO
     *
     * A primeira linha do CSV contem
     * os nomes das colunas.
     *
     * Exemplo:
     * label,x1,x2,x3
     *
     * Essa linha nao representa uma amostra,
     * portanto nao sera armazenada em X.
     */
    if (fgets(line, LINE_SIZE, fp) == NULL) {

        printf("Arquivo CSV vazio.\n");

        free(line);
        fclose(fp);

        return 0;
    }


    /*
     * Descobre a quantidade de colunas.
     *
     * A primeira coluna representa a classe.
     * As demais representam os atributos.
     */
    int total_columns = count_columns(line);

    if (total_columns < 2) {

        printf("CSV precisa ter pelo menos um atributo.\n");

        free(line);
        fclose(fp);

        return 0;
    }

    data->n_features = total_columns - 1;


    /*
     * ALOCACAO INICIAL
     *
     * Inicialmente reservamos espaco para
     * 128 amostras.
     *
     * Caso o arquivo tenha mais amostras,
     * a memoria sera aumentada posteriormente.
     */
    int capacity = 128;

    data->X = (double **) malloc(
        capacity * sizeof(double *)
    );

    data->y = (int *) malloc(
        capacity * sizeof(int)
    );

    if (data->X == NULL || data->y == NULL) {

        printf("Erro ao alocar memoria para o dataset.\n");

        free(line);
        fclose(fp);

        dataset_free(data);

        return 0;
    }


    /*
     * LOOP DE LEITURA
     *
     * Cada repeticao processa uma linha
     * do arquivo CSV.
     */
    while (fgets(line, LINE_SIZE, fp) != NULL) {

        // Ignora linhas vazias.
        if (line[0] == '\n' ||
            line[0] == '\r' ||
            line[0] == '\0') {

            continue;
        }


        /*
         * VERIFICA CAPACIDADE
         *
         * Caso o vetor esteja cheio,
         * aumentamos sua capacidade.
         */
        if (data->n_samples == capacity) {

            capacity *= 2;

            double **new_X = (double **) realloc(
                data->X,
                capacity * sizeof(double *)
            );

            int *new_y = (int *) realloc(
                data->y,
                capacity * sizeof(int)
            );

            if (new_X == NULL || new_y == NULL) {

                printf("Erro ao aumentar memoria.\n");

                if (new_X != NULL) {
                    data->X = new_X;
                }

                if (new_y != NULL) {
                    data->y = new_y;
                }

                free(line);
                fclose(fp);

                dataset_free(data);

                return 0;
            }

            data->X = new_X;
            data->y = new_y;
        }


        /*
         * ALOCACAO DA LINHA
         *
         * Cada amostra recebe um vetor
         * com a quantidade de atributos.
         */
        data->X[data->n_samples] = (double *) malloc(
            data->n_features * sizeof(double)
        );

        if (data->X[data->n_samples] == NULL) {

            printf("Erro ao alocar amostra.\n");

            free(line);
            fclose(fp);

            dataset_free(data);

            return 0;
        }


        /*
         * SEPARACAO DAS COLUNAS
         *
         * A funcao strtok divide a linha
         * utilizando a virgula como separador.
         *
         * O primeiro valor sera a classe.
         */

        char *token = strtok(line, ",");

        if (token == NULL) {

            printf("Linha CSV invalida.\n");

            free(line);
            fclose(fp);

            dataset_free(data);

            return 0;
        }


        /*
         * CONVERSAO DA CLASSE
         *
         * strtol converte texto para inteiro.
         *
         * Aceitamos somente:
         * +1 = classe positiva.
         * -1 = classe negativa.
         */
        char *endptr;

        errno = 0;

        long label = strtol(token, &endptr, 10);

        if (errno != 0 ||
            endptr == token ||
            (*endptr != '\0' &&
             *endptr != '\n' &&
             *endptr != '\r') ||
            (label != -1 && label != 1)) {

            printf(
                "Classe invalida na linha %d.\n",
                data->n_samples + 2
            );

            free(line);
            fclose(fp);

            dataset_free(data);

            return 0;
        }

        data->y[data->n_samples] = (int) label;


        /*
         * CONVERSAO DOS ATRIBUTOS
         *
         * Cada atributo e convertido de texto
         * para double utilizando strtod.
         */
        int feature_index = 0;

        while (
            (token = strtok(NULL, ",\r\n")) != NULL
            && feature_index < data->n_features
        ) {

            errno = 0;

            double value = strtod(token, &endptr);

            /*
             * Verifica se a conversao foi valida.
             */
            if (errno != 0 ||
                endptr == token ||
                (*endptr != '\0' &&
                 *endptr != '\n' &&
                 *endptr != '\r')) {

                printf(
                    "Atributo invalido na linha %d.\n",
                    data->n_samples + 2
                );

                free(line);
                fclose(fp);

                dataset_free(data);

                return 0;
            }

            // Armazena o atributo na matriz.
            data->X[data->n_samples][feature_index] = value;

            feature_index++;
        }


        /*
         * VERIFICACAO DA QUANTIDADE DE ATRIBUTOS
         *
         * Garante que a amostra possui
         * todos os atributos esperados.
         */
        if (feature_index != data->n_features) {

            printf(
                "Quantidade incorreta de atributos na linha %d.\n",
                data->n_samples + 2
            );

            free(line);
            fclose(fp);

            dataset_free(data);

            return 0;
        }


        // Finaliza o armazenamento da amostra.
        data->n_samples++;
    }


    /*
     * FINALIZACAO DA LEITURA
     *
     * Libera a linha temporaria e fecha o arquivo.
     */
    free(line);

    fclose(fp);


    /*
     * Verifica se alguma amostra foi encontrada.
     */
    if (data->n_samples == 0) {

        printf("Nenhuma amostra encontrada no CSV.\n");

        dataset_free(data);

        return 0;
    }


    printf("\nDataset carregado com sucesso!\n");

    printf("Amostras: %d\n", data->n_samples);

    printf("Atributos: %d\n", data->n_features);

    return 1;
}


/*
 * LIBERACAO DE MEMORIA
 *
 * Libera todos os vetores e matrizes
 * utilizados pelo conjunto de dados.
 */
void dataset_free(Dataset *data) {

    if (data == NULL) {
        return;
    }


    /*
     * Primeiro libera cada linha da matriz X.
     */
    if (data->X != NULL) {

        for (int i = 0; i < data->n_samples; i++) {

            free(data->X[i]);
        }
    }


    /*
     * Depois libera a matriz e o vetor de classes.
     */
    free(data->X);

    free(data->y);


    /*
     * Reinicializa os campos.
     */
    data->X = NULL;

    data->y = NULL;

    data->n_samples = 0;

    data->n_features = 0;
}
