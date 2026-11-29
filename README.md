# Trabalho_CD

## Integrantes do Grupo
- **Membro 1:** Igor Resende Shirabiyoshi — Matrícula: 12521BSI241
- **Membro 2:** Matheus Filipe Barcelos Balbino — Matrícula: 12421BSI305
- **Membro 3:** Felipe Medeiros — Matrícula: 12211BSI235

---

## Descrição do Projeto
Repositório dedicado ao desenvolvimento do trabalho final da disciplina de **Ciência de Dados I** (Bacharelado em Sistemas de Informação — FACOM/UFU), focado na análise exploratória, pré-processamento, treinamento, validação e comparação de algoritmos de classificação aplicados à base *Online Shoppers Purchasing Intention Dataset*.

---

## Protocolo Experimental e Dependências

- **Linguagem e bibliotecas:** Python 3.14, `pandas` (3.0.5), `numpy`, `matplotlib`, `seaborn`, `scikit-learn` (1.9.1) e `scipy`.
- **Protocolo comum de avaliação:**
  - Remoção das 125 instâncias duplicadas da base original (restando 12.205 registros, com 15,63% da classe positiva `Revenue = True`).
  - Divisão *holdout* estratificada **80/20** (`test_size=0.2`, `random_state=42`, `stratify=y`), resultando em 9.764 amostras de treino e 2.441 de teste.
  - Validação cruzada exclusivamente no conjunto de treino via `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)`.
  - Tratamento de escala e codificação de variáveis categóricas ajustados exclusivamente nos dados de treino, conforme a exigência de cada algoritmo.

---

## Estrutura do Repositório

- `data/`: base de dados original (`online_shoppers_intention.csv`).
- `src/`: scripts organizados por integrante do grupo (`membro01/`, `membro02/` e `membro03/`).
- `results/`: tabelas (`.csv`), regras extraídas (`.txt`) e gráficos (`.png`) gerados por cada etapa.

---

## Scripts e Execução

Todos os comandos abaixo devem ser executados a partir da **raiz do repositório**:

### Membro 1 — Análise Exploratória de Dados (`src/membro01/`)
- Inspeção inicial da base, diagnóstico de qualidade dos dados, estatísticas descritivas e análise gráfica de distribuições e correlações.
- **Saídas:** tabelas CSV e gráficos PNG salvos em `results/membro01/`.

### Membro 2 — Árvore de Decisão e Random Forest (`src/membro02/`)
- `comum_m2.py`: carregamento da base, remoção de duplicatas, divisão estratificada 80/20, pipeline com `OneHotEncoder` nas variáveis nominais, validação cruzada em 10 folds e cálculo das métricas.
- `modelo01_m2.py`: treinamento e avaliação da Árvore de Decisão (`AD1`, `AD2`, `AD3`).
- `modelo02_m2.py`: treinamento e avaliação do Random Forest (`RF1`, `RF2`, `RF3`).
- `analises_m2.py`: exportação da divisão treino/teste, comparação pareada (Wilcoxon), ajuste de limiar via predições *out-of-fold*, análise de sensibilidade de hiperparâmetros, experimento sem `PageValues`, importância por permutação e extração das regras da árvore `AD2`.
- **Saídas:** tabelas CSV, regras TXT e gráficos PNG salvos em `results/membro02/`.
- **Execução:**
  - `python src/membro02/modelo01_m2.py`
  - `python src/membro02/modelo02_m2.py`
  - `python src/membro02/analises_m2.py`

### Membro 3 — KNN e Regressão Logística (`src/membro03/`)
- `preprocessing_knn_2.py`: pré-processamento para KNN (remoção de duplicatas e colunas constantes, conversão de booleanos para inteiro, `StandardScaler` nas variáveis numéricas e `OneHotEncoder` nas categóricas), salvando os conjuntos em `src/membro03/processados/`.
- `preprocessing_rl_2.py`: pré-processamento para Regressão Logística (remoção da coluna redundante `ExitRates`, transformação `log1p` + `StandardScaler` nas numéricas assimétricas, `StandardScaler` nas demais numéricas e `OneHotEncoder(drop="first")` nas categóricas), salvando os conjuntos em `src/membro03/processados/`.
- `analises_m3_2.py`: comparação pareada em 10 folds (Wilcoxon), avaliação no conjunto de teste, matrizes de confusão, teste de McNemar, ajuste de limiar via predições *out-of-fold*, sensibilidade de hiperparâmetros (`k` e `C`), curvas ROC e Precision-Recall, importância por permutação, coeficientes da Regressão Logística e experimento sem `PageValues`.
- **Saídas:** tabelas CSV e gráficos PNG salvos em `results/membro03/`.
- **Execução:**
  - `python src/membro03/preprocessing_knn_2.py`
  - `python src/membro03/preprocessing_rl_2.py`
  - `python src/membro03/analises_m3_2.py`