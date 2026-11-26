
# ============================================================
# MAKEFILE - PROJETO PERCEPTRON
# ============================================================

# Compilador C
CC = gcc

# Opções de compilação
CFLAGS = -Wall -Wextra -std=c11 -O2

# Bibliotecas adicionais
LIBS = -lm

# Nome do executável
TARGET = perceptron

# Arquivos-fonte
SOURCES = main.c perceptron.c dataset.c

# Arquivos de cabeçalho
HEADERS = perceptron.h dataset.h

# Python
PYTHON = python3

# Pastas do projeto
RESULTADOS = resultados
DADOS = data/processados


# ============================================================
# REGRA PRINCIPAL: COMPILAR O PROGRAMA
# ============================================================

all: $(TARGET)


# ============================================================
# COMPILAÇÃO
# ============================================================

$(TARGET): $(SOURCES) $(HEADERS)
	$(CC) $(CFLAGS) $(SOURCES) -o $(TARGET) $(LIBS)


# ============================================================
# CRIAR PASTAS NECESSÁRIAS
# ============================================================

pastas:
	mkdir -p $(RESULTADOS)
	mkdir -p $(DADOS)
	mkdir -p graficos


# ============================================================
# EXECUTAR PRÉ-PROCESSAMENTO
# ============================================================

preprocessamento:
	$(PYTHON) preprocessamento.py


# ============================================================
# EXECUTAR PÓS-PROCESSAMENTO
# ============================================================

posprocessamento:
	$(PYTHON) posprocessamento.py


# ============================================================
# EXPERIMENTO: BASE LINEARMENTE SEPARÁVEL
# ============================================================

separavel: $(TARGET) pastas
	./$(TARGET) $(DADOS)/separavel_train.csv $(DADOS)/separavel_test.csv


# ============================================================
# EXPERIMENTO: BASE XOR
# ============================================================

xor: $(TARGET) pastas
	./$(TARGET) $(DADOS)/xor_train.csv $(DADOS)/xor_test.csv


# ============================================================
# EXPERIMENTO: BASE MUSHROOM
# ============================================================

mushroom: $(TARGET) pastas
	./$(TARGET) $(DADOS)/mushroom_train.csv $(DADOS)/mushroom_test.csv


# ============================================================
# EXECUTAR TODOS OS EXPERIMENTOS
# ============================================================

experimentos: separavel
	mkdir -p resultados/separavel
	cp resultados/*.csv resultados/separavel/

	$(MAKE) xor
	mkdir -p resultados/xor
	cp resultados/*.csv resultados/xor/

	$(MAKE) mushroom
	mkdir -p resultados/mushroom
	cp resultados/*.csv resultados/mushroom/


# ============================================================
# LIMPAR ARQUIVOS GERADOS
# ============================================================

clean:
	rm -f $(TARGET)

clean-resultados:
	rm -f resultados/*.csv
	rm -f graficos/*.png


# ============================================================
# AJUDA
# ============================================================

help:
	@echo "======================================"
	@echo " COMANDOS DISPONIVEIS"
	@echo "======================================"
	@echo "make                  - Compilar"
	@echo "make pastas           - Criar pastas"
	@echo "make preprocessamento - Preparar bases"
	@echo "make separavel        - Executar base separavel"
	@echo "make xor              - Executar base XOR"
	@echo "make mushroom         - Executar base Mushroom"
	@echo "make experimentos     - Executar todas as bases"
	@echo "make posprocessamento - Gerar graficos"
	@echo "make clean            - Remover executavel"
	@echo "make clean-resultados - Limpar resultados e graficos"


.PHONY: all pastas preprocessamento posprocessamento \
        separavel xor mushroom experimentos clean \
        clean-resultados help
