Aqui está o `README.md` completo, pronto para você copiar e colar direto no arquivo da raiz (sem blocos de código dentro dele para não dar problema de visualização na tela):

```text
# Trabalho_CD

## Integrantes do Grupo
- **Membro 1:** Igor Resende Shirabiyoshi - Matrícula: 12521BSI241
- **Membro 2:** Matheus Filipe Barcelos Balbino - Matrícula: 12421BSI305
- **Membro 3:** Felipe Medeiros - Matrícula: 12211BSI235

---

## Descrição do Projeto
Repositório dedicado ao desenvolvimento do trabalho final da disciplina de Ciência de Dados I (Sistemas de Informação - UFU), focado em aplicar, avaliar e comparar algoritmos de classificação na base de dados "Online Shoppers Purchasing Intention Dataset".

---

## Protocolo Experimental e Dependências
- **Bibliotecas:** `pandas` (3.0.5), `numpy`, `matplotlib`, `seaborn`, `scikit-learn` (1.9.1) e `scipy`.
- **Protocolo comum de avaliação:**
  - Remoção das 125 linhas duplicadas da base original (12.205 instâncias restantes).
  - Divisão holdout estratificada 80/20 (`test_size=0.2`, `random_state=42`, `stratify=y`).
  - Validação cruzada no conjunto de treino com `StratifiedKFold(10, shuffle=True, random_state=42)`.
  - Normalização e codificação de variáveis categóricas aplicadas conforme a necessidade de cada modelo.

---

## Estrutura dos Códigos e Como Executar

Todos os scripts devem ser executados a partir da raiz do repositório.

### Membro 1 — Análise Exploratória de Dados (`src/membro01/`)
- Scripts responsáveis pela inspeção inicial da base, diagnóstico de qualidade dos dados, estatísticas descritivas e geração dos gráficos exploratórios.
- **Saídas:** tabelas CSV e gráficos PNG salvos em `results/membro01/`.

### Membro 2 — Árvore de Decisão e Random Forest (`src/membro02/`)
- `comum_m2.py`: carregamento da base, remoção de duplicatas, divisão estratificada 80/20, pipeline com `OneHotEncoder` nas variáveis nominais, validação cruzada em 10 folds e cálculo das métricas.
- `modelo01_m2.py`: treinamento e avaliação da Árvore de Decisão (`AD1`, `AD2`, `AD3`).
- `modelo02_m2.py`: treinamento e avaliação do Random Forest (`RF1`, `RF2`, `RF3`).
- `analises_m2.py`: exportação da divisão treino/teste, comparação pareada (Wilcoxon), ajuste de limiar via predições out-of-fold, análise de sensibilidade de hiperparâmetros, experimento sem `PageValues`, importância por permutação e extração de regras/árvore do `AD2`.
- **Saídas:** tabelas CSV, regras TXT e gráficos PNG salvos em `results/membro02/`.

Comandos de execução:
python src/membro02/modelo01_m2.py
python src/membro02/modelo02_m2.py
python src/membro02/analises_m2.py

### Membro 3 — KNN e Regressão Logística (`src/membro03/`)
- `preprocessing_knn_2.py`: pré-processamento para KNN (remoção de duplicatas e colunas constantes, conversão de booleanos para inteiro, `StandardScaler` nas variáveis numéricas e `OneHotEncoder` nas categóricas), salvando os CSVs em `src/membro03/processados/`.
- `preprocessing_rl_2.py`: pré-processamento para Regressão Logística (remoção da coluna redundante `ExitRates`, `log1p` + `StandardScaler` nas numéricas com cauda longa, `StandardScaler` nas demais numéricas e `OneHotEncoder(drop="first")` nas categóricas), salvando os CSVs em `src/membro03/processados/`.
- `analises_m3_2.py`: comparação pareada em 10 folds (Wilcoxon), avaliação no teste, matrizes de confusão, teste de McNemar, ajuste de limiar via predições out-of-fold, análise de sensibilidade (`k` e `C`), curvas ROC e Precision-Recall, importância por permutação, coeficientes da Regressão Logística e experimento sem `PageValues`.
- **Saídas:** tabelas CSV e gráficos PNG salvos em `results/membro03/`.

Comandos de execução:
python src/membro03/preprocessing_knn_2.py
python src/membro03/preprocessing_rl_2.py
python src/membro03/analises_m3_2.py
```

E para enviar tudo ao GitHub removendo o `README.md` antigo de `src/membro03/`:

```text
git rm --ignore-unmatch src/membro03/README.md
git add .
git commit -m "Padroniza protocolo 80/20, atualiza resultados do membro 02 e unifica README"
git push origin main

```