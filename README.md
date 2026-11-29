# Trabalho_CD

## Integrantes do Grupo
* **Membro 1:** Igor Resende Shirabiyoshi - Matrícula: 12521BSI241
* **Membro 2:** Matheus Filipe Barcelos Balbino - Matrícula: 12421BSI305
* **Membro 3:** Felipe Medeiros - Matrícula: 12211BSI235

---

## Descrição do Projeto
Repositório dedicado ao desenvolvimento do trabalho final da disciplina de Ciência de Dados I (Sistemas de Informação - UFU), focado em aplicar, avaliar e comparar algoritmos de classificação na base de dados "Online Shoppers Purchasing Intention Dataset".

---

## Protocolo Experimental e Dependências
* **Bibliotecas:** `pandas` (3.0.5), `numpy`, `matplotlib`, `seaborn`, `scikit-learn` (1.9.1) e `scipy`.
* **Protocolo comum de avaliação:**
  * Remoção das 125 linhas duplicadas da base original.
  * Divisão holdout estratificada 70/30 (`random_state=42`).
  * Validação cruzada no conjunto de treino com `StratifiedKFold(10, shuffle=True, random_state=42)`.
  * Normalização aplicada exclusivamente dentro do `Pipeline` nos algoritmos que exigem ajuste de escala.

---

## Estrutura dos Códigos e Como Executar

Todos os scripts devem ser executados a partir da raiz do repositório.

### Membro 1 — Análise Exploratória de Dados (`src/membro01/`)
* Scripts responsáveis pela inspeção inicial da base, diagnóstico de qualidade dos dados, estatísticas descritivas e geração dos gráficos exploratórios.
* **Saídas:** tabelas CSV e gráficos PNG salvos em `results/membro01/`.

### Membro 2 — Árvore de Decisão e Random Forest (`src/membro02/`)
* `comum_m2.py`: carregamento da base, remoção de duplicatas, divisão estratificada, pipeline e cálculo das métricas.
* `modelo01_m2.py`: treinamento e avaliação da Árvore de Decisão (`AD1`, `AD2`, `AD3`).
* `modelo02_m2.py`: treinamento e avaliação do Random Forest (`RF1`, `RF2`, `RF3`).
* `analises_m2.py`: teste pareado, ajuste de limiar, sensibilidade de hiperparâmetros, experimento sem `PageValues` e importância por permutação.
* **Saídas:** tabelas CSV, regras TXT e gráficos PNG salvos em `results/membro02/`.

```bash
python src/membro02/modelo01_m2.py
python src/membro02/modelo02_m2.py
python src/membro02/analises_m2.py
```

### Membro 3 — KNN e Regressão Logística (`src/membro03/`)
* Scripts destinados ao treinamento, validação e avaliação dos modelos K-Nearest Neighbors (KNN) e Regressão Logística.
* **Saídas:** resultados e gráficos salvos em `results/membro03/`.