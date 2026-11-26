
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dataset.h"
#include "perceptron.h"

/*
 * Função responsável por avaliar o Perceptron
 * utilizando um conjunto de dados de teste.
 *
 * Também salva as previsões e as métricas em CSV,
 * permitindo que o Python gere gráficos posteriormente.
 */
void avaliar_perceptron(
    Perceptron *rede,
    Dataset *dados,
    const char *arquivo_metricas,
    const char *arquivo_previsoes
) {

    // Contadores da matriz de confusão.
    int VP = 0; // Verdadeiros positivos
    int VN = 0; // Verdadeiros negativos
    int FP = 0; // Falsos positivos
    int FN = 0; // Falsos negativos

    // Arquivo que armazenará as previsões.
    FILE *arquivo = fopen(arquivo_previsoes, "w");

    if (arquivo == NULL) {
        printf("Erro ao criar arquivo de previsoes.\n");
        return;
    }

    // Cabeçalho do CSV.
    fprintf(arquivo, "real,predicted\n");

    /*
     * Percorre todas as amostras do conjunto de teste.
     *
     * A função perceptron_predict recebe uma amostra
     * e retorna a classe prevista: -1 ou +1.
     */
    for (int i = 0; i < dados->n_samples; i++) {

        int classe_real = dados->y[i];

        int classe_prevista = perceptron_predict(
            rede,
            dados->X[i]
        );

        // Atualiza os contadores da matriz de confusão.
        if (classe_real == 1 && classe_prevista == 1) {
            VP++;
        }
        else if (classe_real == -1 && classe_prevista == -1) {
            VN++;
        }
        else if (classe_real == -1 && classe_prevista == 1) {
            FP++;
        }
        else if (classe_real == 1 && classe_prevista == -1) {
            FN++;
        }

        // Salva o resultado da classificação.
        fprintf(
            arquivo,
            "%d,%d\n",
            classe_real,
            classe_prevista
        );
    }

    fclose(arquivo);

    /*
     * Cálculo das métricas de avaliação.
     *
     * Acurácia  = classificações corretas / total
     * Precisão  = VP / (VP + FP)
     * Recall    = VP / (VP + FN)
     * F1-score  = média harmônica entre precisão e recall
     */

    double total = dados->n_samples;

    double acuracia = (VP + VN) / total;

    double precisao = 0.0;
    double recall = 0.0;
    double f1 = 0.0;

    if (VP + FP > 0) {
        precisao = (double) VP / (VP + FP);
    }

    if (VP + FN > 0) {
        recall = (double) VP / (VP + FN);
    }

    if (precisao + recall > 0) {
        f1 = 2.0 * (precisao * recall) /
             (precisao + recall);
    }

    // Exibe os resultados no terminal.
    printf("\n========== RESULTADOS ==========\n");

    printf("Total de amostras: %d\n", dados->n_samples);

    printf("Acuracia:  %.4f\n", acuracia);
    printf("Precisao:  %.4f\n", precisao);
    printf("Recall:    %.4f\n", recall);
    printf("F1-score:  %.4f\n", f1);

    printf("\nMatriz de confusao:\n");

    printf("                 Previsto -1   Previsto +1\n");
    printf("Real -1          %10d   %10d\n", VN, FP);
    printf("Real +1          %10d   %10d\n", FN, VP);

    /*
     * Salva as métricas em CSV.
     * O Pandas poderá ler esse arquivo posteriormente.
     */

    FILE *metricas = fopen(arquivo_metricas, "w");

    if (metricas == NULL) {
        printf("Erro ao criar arquivo de metricas.\n");
        return;
    }

    fprintf(
        metricas,
        "samples,accuracy,precision,recall,f1,vn,fp,fn,vp\n"
    );

    fprintf(
        metricas,
        "%d,%.6f,%.6f,%.6f,%.6f,%d,%d,%d,%d\n",
        dados->n_samples,
        acuracia,
        precisao,
        recall,
        f1,
        VN,
        FP,
        FN,
        VP
    );

    fclose(metricas);
}


/*
 * FUNÇÃO PRINCIPAL
 *
 * É a primeira função executada pelo programa.
 */
int main(int argc, char *argv[]) {

    /*
     * Verifica se o usuário informou os arquivos
     * de treinamento e teste.
     *
     * Exemplo:
     * ./perceptron treino.csv teste.csv
     */

    if (argc < 3) {

        printf("Uso correto:\n");

        printf(
            "./perceptron treino.csv teste.csv "
            "[taxa_aprendizado] [epocas]\n"
        );

        return 1;
    }

    // Caminhos dos arquivos CSV.
    const char *arquivo_treino = argv[1];
    const char *arquivo_teste = argv[2];

    /*
     * Parâmetros configuráveis.
     *
     * Caso o usuário não informe os valores,
     * serão utilizados os valores padrão.
     */

    double taxa_aprendizado = 0.001;
    int epocas = 100;

    if (argc >= 4) {
        taxa_aprendizado = atof(argv[3]);
    }

    if (argc >= 5) {
        epocas = atoi(argv[4]);
    }

    /*
     * Inicialização dos conjuntos de dados.
     *
     * A estrutura Dataset será definida em dataset.h.
     */

    Dataset treinamento = {0};
    Dataset teste = {0};

    printf("Carregando conjunto de treinamento...\n");

    if (!dataset_load_csv(arquivo_treino, &treinamento)) {
        printf("Erro ao carregar dados de treinamento.\n");
        return 1;
    }

    printf("Carregando conjunto de teste...\n");

    if (!dataset_load_csv(arquivo_teste, &teste)) {

        printf("Erro ao carregar dados de teste.\n");

        dataset_free(&treinamento);

        return 1;
    }

    /*
     * Verifica se os conjuntos possuem
     * a mesma quantidade de atributos.
     */

    if (treinamento.n_features != teste.n_features) {

        printf("Erro: quantidade de atributos diferente.\n");

        dataset_free(&treinamento);
        dataset_free(&teste);

        return 1;
    }

    printf("\n========== CONFIGURACAO ==========\n");

    printf("Amostras de treinamento: %d\n",
           treinamento.n_samples);

    printf("Amostras de teste: %d\n",
           teste.n_samples);

    printf("Quantidade de atributos: %d\n",
           treinamento.n_features);

    printf("Taxa de aprendizado: %.4f\n",
           taxa_aprendizado);

    printf("Quantidade de epocas: %d\n",
           epocas);

    /*
     * Inicialização do Perceptron.
     *
     * A quantidade de entradas da rede será
     * determinada automaticamente pela base.
     */

    Perceptron rede;

    if (!perceptron_init(
        &rede,
        treinamento.n_features,
        taxa_aprendizado,
        epocas
    )) {

        printf("Erro ao inicializar o Perceptron.\n");

        dataset_free(&treinamento);
        dataset_free(&teste);

        return 1;
    }

    /*
     * TREINAMENTO
     *
     * O algoritmo será executado utilizando
     * somente os dados de treinamento.
     *
     * O histórico será salvo em CSV para
     * posteriormente gerar gráficos no Python.
     */

    printf("\n========== TREINAMENTO ==========\n");

    perceptron_train(
        &rede,
        treinamento.X,
        treinamento.y,
        treinamento.n_samples,
        "resultados/history.csv"
    );

    /*
     * AVALIAÇÃO
     *
     * Depois do treinamento, a rede será
     * aplicada ao conjunto de teste.
     */

    printf("\n========== AVALIACAO ==========\n");

    avaliar_perceptron(
        &rede,
        &teste,
        "resultados/metrics.csv",
        "resultados/predictions.csv"
    );

    /*
     * Liberação da memória.
     *
     * É importante liberar os espaços alocados
     * dinamicamente para evitar vazamentos de memória.
     */

    perceptron_free(&rede);

    dataset_free(&treinamento);

    dataset_free(&teste);

    printf("\nPrograma finalizado!\n");

    return 0;
}
