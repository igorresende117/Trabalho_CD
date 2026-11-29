from pathlib import Path
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

C_VALUES = [0.01, 0.1, 1, 10, 100]

OUT_DIR = Path(__file__).resolve().parent / "processados"

train = pd.read_csv(OUT_DIR / "rl_train.csv")
test = pd.read_csv(OUT_DIR / "rl_test.csv")

X_train, y_train = train.drop(columns=["Revenue"]), train["Revenue"]
X_test, y_test = test.drop(columns=["Revenue"]), test["Revenue"]

# --- Escolher melhor C com validação cruzada ---
results = {}
for c in C_VALUES:
    lr = LogisticRegression(C=c, max_iter=1000)
    scores = cross_val_score(lr, X_train, y_train, cv=5, scoring="f1", n_jobs=-1)
    results[c] = scores.mean()
    print(f"C={c:6.2f}  CV F1 = {scores.mean():.4f}  (± {scores.std():.4f})")

best_c = max(results, key=lambda c: results[c])
print(f"\nMelhor C: {best_c}  (CV F1 = {results[best_c]:.4f})")

lr = LogisticRegression(C=best_c, max_iter=1000).fit(X_train, y_train)

# --- Prever no conjunto de teste ---
y_pred = lr.predict(X_test)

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
).to_csv(OUT_DIR / "predictions_rl.csv", index=False)
