"""Modelo 2: Random Forest, três configurações."""
from sklearn.ensemble import RandomForestClassifier

from comum_m2 import SEED, executar_experimento

CONFIGS = {
    "RF1": RandomForestClassifier(n_estimators=100, random_state=SEED),  # padrão
    "RF2": RandomForestClassifier(n_estimators=300, min_samples_leaf=10, random_state=SEED),
    "RF3": RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                  class_weight="balanced", random_state=SEED),
}

if __name__ == "__main__":
    executar_experimento(CONFIGS, "random_forest", "Random Forest: conjunto de teste")
