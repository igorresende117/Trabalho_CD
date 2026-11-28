# Membro 2: Árvore de Decisão e Random Forest

Executar a partir da raiz do repositório (testado com scikit-learn 1.9.1 e pandas 3.0.5; usa também SciPy):

    python src/membro02/modelo01_m2.py   # Árvore de Decisão (AD1, AD2, AD3)
    python src/membro02/modelo02_m2.py   # Random Forest (RF1, RF2, RF3)
    python src/membro02/analises_m2.py   # teste pareado, limiar, sensibilidade, sem PageValues, importância

`comum_m2.py` reúne o carregamento, a divisão, o pipeline e as medidas.
As saídas ficam em `results/membro02/`.

Para comparar os quatro algoritmos, usar o mesmo protocolo: remover duplicatas,
holdout estratificado 70/30 (random_state=42) e StratifiedKFold(10, shuffle=True,
random_state=42) no treino. Normalização, quando necessária, deve ficar dentro do Pipeline.
