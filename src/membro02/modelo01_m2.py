"""Modelo 1: Árvore de Decisão (CART), três configurações."""
from sklearn.tree import DecisionTreeClassifier

from comum_m2 import SEED, executar_experimento

CONFIGS = {
    "AD1": DecisionTreeClassifier(random_state=SEED),  # sem poda (padrão)
    "AD2": DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=SEED),
    "AD3": DecisionTreeClassifier(max_depth=5, min_samples_leaf=20,
                                  class_weight="balanced", random_state=SEED),
}

if __name__ == "__main__":
    executar_experimento(CONFIGS, "arvore", "Árvore de Decisão: conjunto de teste")
