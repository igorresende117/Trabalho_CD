from pathlib import Path
import pandas as pd

from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

MAX_K = 21

OUT_DIR = Path(__file__).resolve().parent / "processados"

train = pd.read_csv(OUT_DIR / "knn_train.csv")
test = pd.read_csv(OUT_DIR / "knn_test.csv")

X_train, y_train = train.drop(columns=["Revenue"]), train["Revenue"]
X_test, y_test = test.drop(columns=["Revenue"]), test["Revenue"]

# --- Escolher melhor k com validação cruzada ---
results = {}
for k in range(1, MAX_K + 1, 2):
    knn = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn, X_train, y_train, cv=5, scoring="f1", n_jobs=-1)
    results[k] = scores.mean()
    print(f"k={k:3d}  CV F1 = {scores.mean():.4f}  (± {scores.std():.4f})")

best_k = max(results, key=lambda k: results[k])
print(f"\nMelhor k: {best_k}  (CV F1 = {results[best_k]:.4f})")

knn = KNeighborsClassifier(n_neighbors=best_k).fit(X_train, y_train)

# --- Prever no conjunto de teste ---
y_pred = knn.predict(X_test)

print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"F1:       {f1_score(y_test, y_pred):.4f}")

# --- Matriz de confusão ---
cm = confusion_matrix(y_test, y_pred)

print("\nMatriz de confusão:")
print(cm)

tn, fp, fn, tp = cm.ravel()
print("\n")
print(f"TN: {tn}")
print(f"FN: {fn}")
print(f"TP: {tp}")
print(f"FP: {fp}")


# --- Salvar previsões ---
pd.DataFrame(
    {
        "actual": y_test.values,
        "predicted": y_pred,
    }
).to_csv(OUT_DIR / "predictions_test.csv", index=False)
