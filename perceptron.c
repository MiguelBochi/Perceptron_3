
#include "perceptron.h"

#include <stdio.h>
#include <stdlib.h>
#include <math.h>


/*
 * INICIALIZACAO DO PERCEPTRON
 *
 * Inicializa os pesos e o bias com zero.
 */
int perceptron_init(
    Perceptron *p,
    int n_features,
    double learning_rate,
    int epochs
) {

    // Verifica se os parametros sao validos.
    if (p == NULL ||
        n_features <= 0 ||
        learning_rate <= 0.0 ||
        epochs <= 0) {

        return 0;
    }

    // Define a quantidade de entradas.
    p->n_features = n_features;

    // Define a taxa de aprendizado.
    p->learning_rate = learning_rate;

    // Define a quantidade de epocas.
    p->epochs = epochs;

    // Inicializa o bias com zero.
    p->bias = 0.0;

    /*
     * Aloca memoria para o vetor de pesos.
     *
     * Cada entrada da rede tera um peso.
     * calloc inicializa todos os pesos com zero.
     */
    p->weights = (double *) calloc(
        n_features,
        sizeof(double)
    );

    // Verifica se a alocacao foi realizada.
    if (p->weights == NULL) {
        return 0;
    }

    return 1;
}


/*
 * LIBERACAO DE MEMORIA
 *
 * Libera o vetor de pesos alocado dinamicamente.
 */
void perceptron_free(Perceptron *p) {

    if (p != NULL) {

        free(p->weights);

        p->weights = NULL;

        p->n_features = 0;
    }
}


/*
 * CALCULO DA ENTRADA LIQUIDA
 *
 * Calcula a soma ponderada dos atributos
 * multiplicados pelos respectivos pesos,
 * adicionando o bias.
 *
 * net = bias + (w1*x1) + (w2*x2) + ...
 */
static double calcular_net(
    const Perceptron *p,
    const double *x
) {

    double net = p->bias;

    for (int i = 0; i < p->n_features; i++) {

        net += p->weights[i] * x[i];
    }

    return net;
}


/*
 * FUNCAO DE ATIVACAO
 *
 * Utiliza a funcao degrau bipolar.
 *
 * Se net >= 0, retorna +1.
 * Se net < 0, retorna -1.
 */
static int funcao_ativacao(double net) {

    if (net >= 0.0) {

        return 1;

    } else {

        return -1;
    }
}


/*
 * PREDICAO
 *
 * Recebe uma amostra e determina
 * a classe prevista pela rede.
 */
int perceptron_predict(
    const Perceptron *p,
    const double *x
) {

    // Calcula a soma ponderada.
    double net = calcular_net(p, x);

    // Aplica a funcao de ativacao.
    return funcao_ativacao(net);
}


/*
 * TREINAMENTO DO PERCEPTRON
 *
 * O treinamento utiliza o algoritmo de aprendizado
 * supervisionado com atualizacao online dos pesos.
 *
 * Para cada amostra:
 *
 * 1. Calcula a saida da rede.
 * 2. Compara a saida com a classe esperada.
 * 3. Atualiza os pesos caso exista erro.
 */
void perceptron_train(
    Perceptron *p,
    double **X,
    const int *y,
    int n_samples,
    const char *history_path
) {

    // Abre o arquivo para registrar o erro por epoca.
    FILE *history = fopen(history_path, "w");

    if (history == NULL) {

        printf("Erro ao criar arquivo de historico.\n");

        return;
    }

    // Cabecalho do arquivo CSV.
    fprintf(history, "epoch,error_rate,errors\n");


    /*
     * Vetor utilizado para embaralhar
     * a ordem das amostras em cada epoca.
     */
    int *indices = (int *) malloc(
        n_samples * sizeof(int)
    );

    if (indices == NULL) {

        printf("Erro ao alocar memoria para indices.\n");

        fclose(history);

        return;
    }

    // Inicializa o gerador de numeros aleatorios.
    srand(42);

    // Inicializa os indices das amostras.
    for (int i = 0; i < n_samples; i++) {

        indices[i] = i;
    }


    /*
     * LOOP PRINCIPAL DE TREINAMENTO
     *
     * Cada repeticao representa uma epoca.
     */
    for (int epoch = 1; epoch <= p->epochs; epoch++) {

        /*
         * EMBARALHAMENTO
         *
         * Modifica a ordem das amostras
         * para evitar que a rede aprenda
         * sempre na mesma sequencia.
         */
        for (int i = n_samples - 1; i > 0; i--) {

            int j = rand() % (i + 1);

            int temp = indices[i];

            indices[i] = indices[j];

            indices[j] = temp;
        }


        // Contador de classificacoes incorretas.
        int errors = 0;


        /*
         * PERCORRE TODAS AS AMOSTRAS
         * DO CONJUNTO DE TREINAMENTO.
         */
        for (int k = 0; k < n_samples; k++) {

            // Recupera o indice original da amostra.
            int i = indices[k];

            // Calcula a entrada liquida.
            double net = calcular_net(p, X[i]);

            // Calcula a saida prevista.
            int prediction = funcao_ativacao(net);

            // Recupera a classe esperada.
            int target = y[i];


            /*
             * VERIFICACAO DO ERRO
             *
             * Se a classificacao estiver incorreta,
             * os pesos e o bias serao atualizados.
             */
            if (prediction != target) {

                errors++;


                /*
                 * REGRA DE APRENDIZADO DO PERCEPTRON
                 *
                 * w(novo) = w(atual) + taxa * erro * entrada
                 *
                 * Como os rotulos sao -1 e +1,
                 * utilizamos diretamente o target.
                 */
                for (int j = 0; j < p->n_features; j++) {

                    p->weights[j] +=
                        p->learning_rate *
                        target *
                        X[i][j];
                }


                /*
                 * Atualizacao do bias.
                 *
                 * bias(novo) = bias(atual) + taxa * target
                 */
                p->bias +=
                    p->learning_rate * target;
            }
        }


        /*
         * CALCULO DA TAXA DE ERRO
         *
         * Taxa de erro = erros / total de amostras
         */
        double error_rate =
            (double) errors / n_samples;


        // Registra os resultados da epoca no CSV.
        fprintf(
            history,
            "%d,%.8f,%d\n",
            epoch,
            error_rate,
            errors
        );


        // Mostra o progresso do treinamento.
        printf(
            "Epoca %d/%d - Erros: %d - Taxa de erro: %.4f\n",
            epoch,
            p->epochs,
            errors,
            error_rate
        );


        /*
         * CRITERIO DE PARADA
         *
         * Se todas as amostras forem classificadas
         * corretamente, o treinamento terminou.
         */
        if (errors == 0) {

            printf(
                "Treinamento convergiu na epoca %d.\n",
                epoch
            );

            /*
             * Preenche as epocas restantes com erro zero,
             * mantendo o tamanho do historico constante.
             */
            for (int e = epoch + 1; e <= p->epochs; e++) {

                fprintf(
                    history,
                    "%d,0.00000000,0\n",
                    e
                );
            }

            break;
        }
    }


    // Libera a memoria dos indices.
    free(indices);

    // Fecha o arquivo de historico.
    fclose(history);
}


/*
 * SALVAMENTO DO MODELO
 *
 * Salva os pesos, o bias e a taxa de aprendizado
 * para permitir a recuperacao dos parametros.
 */
int perceptron_save(
    const Perceptron *p,
    const char *path
) {

    FILE *arquivo = fopen(path, "w");

    if (arquivo == NULL) {

        printf("Erro ao salvar o modelo.\n");

        return 0;
    }

    // Salva a quantidade de entradas.
    fprintf(arquivo, "%d\n", p->n_features);

    // Salva o bias.
    fprintf(arquivo, "%.17g\n", p->bias);

    // Salva a taxa de aprendizado.
    fprintf(arquivo, "%.17g\n", p->learning_rate);

    // Salva todos os pesos.
    for (int i = 0; i < p->n_features; i++) {

        fprintf(
            arquivo,
            "%.17g\n",
            p->weights[i]
        );
    }

    fclose(arquivo);

    return 1;
}
