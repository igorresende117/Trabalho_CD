import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.neighbors import KNeighborsClassifier

warnings.filterwarnings("ignore")

SEED = 42
MAX_K = 21
C_VALUES = [0.01, 0.1, 1, 10, 100]

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "processados"
RESULTS_DIR = HERE.parents[1] / "results" / "membro03"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# --- Abrir arquivos ---
knn_tr = pd.read_csv(OUT_DIR / "knn_train.csv")
knn_te = pd.read_csv(OUT_DIR / "knn_test.csv")
lr_tr = pd.read_csv(OUT_DIR / "rl_train.csv")
lr_te = pd.read_csv(OUT_DIR / "rl_test.csv")

Xk_tr, yk_tr = knn_tr.drop(columns=["Revenue"]), knn_tr["Revenue"]
Xk_te, yk_te = knn_te.drop(columns=["Revenue"]), knn_te["Revenue"]
Xl_tr, yl_tr = lr_tr.drop(columns=["Revenue"]), lr_tr["Revenue"]
Xl_te, yl_te = lr_te.drop(columns=["Revenue"]), lr_te["Revenue"]

assert (
    yk_te.values == yl_te.values
).all(), "KNN e LogReg têm divisões treino/teste diferentes!"

print(f"Treino: {len(yk_tr)} instâncias, {yk_tr.sum()} compras ({yk_tr.mean():.2%})")
print(f"Teste:  {len(yk_te)} instâncias, {yk_te.sum()} compras ({yk_te.mean():.2%})")
print(f"Baseline 'nunca compra' no teste: acc={1 - yk_te.mean():.4f}, f1=0.0000")
print(f"Features KNN: {Xk_tr.shape[1]}  |  Features LogReg: {Xl_tr.shape[1]}\n")


def metricas(y, yhat, prob):
    return {
        "accuracy": accuracy_score(y, yhat),
        "precision": precision_score(y, yhat),
        "recall": recall_score(y, yhat),
        "f1": f1_score(y, yhat),
        "roc_auc": roc_auc_score(y, prob),
        "pr_auc": average_precision_score(y, prob),
    }


# ------ 1) Comparação pareada via 10-fold CV no treino ------
print("1) COMPARAÇÃO PAREADA (10-fold CV no treino)")
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
scorings = ["f1", "roc_auc", "average_precision"]

k_scores = {}
for k in range(1, MAX_K + 1, 2):
    r = cross_validate(
        KNeighborsClassifier(n_neighbors=k),
        Xk_tr,
        yk_tr,
        cv=cv,
        scoring=scorings,
        n_jobs=-1,
    )
    k_scores[k] = r
best_k = max(k_scores, key=lambda k: k_scores[k]["test_f1"].mean())

c_scores = {}
for c in C_VALUES:
    r = cross_validate(
        LogisticRegression(C=c, max_iter=1000),
        Xl_tr,
        yl_tr,
        cv=cv,
        scoring=scorings,
        n_jobs=-1,
    )
    c_scores[c] = r
best_c = max(c_scores, key=lambda c: c_scores[c]["test_f1"].mean())

print(f"  melhor k (KNN): {best_k}  |  melhor C (LogReg): {best_c}")
print("  (devem bater com knn.py e lr.py)\n")

linhas = []
for metrica in scorings:
    a = k_scores[best_k][f"test_{metrica}"]
    b = c_scores[best_c][f"test_{metrica}"]
    d = a - b
    linhas.append(
        {
            "medida": metrica,
            "knn_media": a.mean(),
            "lr_media": b.mean(),
            "diferenca": d.mean(),
            "folds_knn_melhor": int((d > 0).sum()),
            "p_wilcoxon": wilcoxon(d).pvalue if (d != 0).any() else 1.0,
        }
    )
pareado = pd.DataFrame(linhas).round(4)
pareado.to_csv(RESULTS_DIR / "comparacao_pareada.csv", index=False)
print(pareado.to_string(index=False))

# ------ 2) Métricas no teste + matrizes de confusão ------
print("\n2) MÉTRICAS NO TESTE")
knn = KNeighborsClassifier(n_neighbors=best_k).fit(Xk_tr, yk_tr)
lr = LogisticRegression(C=best_c, max_iter=1000).fit(Xl_tr, yl_tr)

prob_knn = knn.predict_proba(Xk_te)[:, 1]
prob_lr = lr.predict_proba(Xl_te)[:, 1]
pred_knn = knn.predict(Xk_te)
pred_lr = lr.predict(Xl_te)

met = pd.DataFrame(
    {
        "KNN": metricas(yk_te, pred_knn, prob_knn),
        "LogReg": metricas(yl_te, pred_lr, prob_lr),
    }
).T.round(4)
met.to_csv(RESULTS_DIR / "metricas_teste.csv")
print(met.to_string())

cm_knn = confusion_matrix(yk_te, pred_knn)
cm_lr = confusion_matrix(yl_te, pred_lr)
cm_df = pd.DataFrame(
    {
        "KNN": pd.Series(cm_knn.ravel(), index=["TN", "FP", "FN", "TP"]),
        "LogReg": pd.Series(cm_lr.ravel(), index=["TN", "FP", "FN", "TP"]),
    }
)
cm_df.to_csv(RESULTS_DIR / "matrizes_confusao.csv")
print("\nMatrizes de confusão (melhores hiperparâmetros):")
print(cm_df.to_string())

# --- Plot das matrizes de confusão: k = 1,3,5 e C = 0.1,1,10 ---
K_PLOT = [1, 3, 5]
C_PLOT = [0.1, 1, 10]

fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")

for col, k in enumerate(K_PLOT):
    modelo = KNeighborsClassifier(n_neighbors=k).fit(Xk_tr, yk_tr)
    cm = confusion_matrix(yk_te, modelo.predict(Xk_te))
    ax = axes[0, col]
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Não compra", "Compra"],
    )
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"KNN (k={k})")
    ax.set_xlabel("Previsto")
    ax.set_ylabel("Real")
    rotulos = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            cor_texto = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(
                j,
                i - 0.22,
                rotulos[i][j],
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color=cor_texto,
            )

for col, c in enumerate(C_PLOT):
    modelo = LogisticRegression(C=c, max_iter=1000).fit(Xl_tr, yl_tr)
    cm = confusion_matrix(yl_te, modelo.predict(Xl_te))
    ax = axes[1, col]
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Não compra", "Compra"],
    )
    disp.plot(ax=ax, cmap="Oranges", colorbar=False, values_format="d")
    ax.set_title(f"LogReg (C={c})")
    ax.set_xlabel("Previsto")
    ax.set_ylabel("Real")
    rotulos = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            cor_texto = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(
                j,
                i - 0.22,
                rotulos[i][j],
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color=cor_texto,
            )

fig.savefig(RESULTS_DIR / "matrizes_confusao.png", dpi=170)
plt.close(fig)

# ------ 3) McNemar (teste pareado nas predições do teste) ------
print("\n3) MCNEMAR (predições no teste, mesmo conjunto)")
ok_knn = pred_knn == yk_te.values
ok_lr = pred_lr == yl_te.values
b = int((ok_knn & ~ok_lr).sum())
c = int((~ok_knn & ok_lr).sum())
p = binomtest(min(b, c), b + c, 0.5).pvalue if (b + c) > 0 else 1.0
print(f"  KNN certo / LogReg errado: {b}")
print(f"  KNN errado / LogReg certo: {c}")
print(f"  p-valor (binomial exato):  {p:.4f}")
pd.DataFrame(
    [{"knn_certo_lr_errado": b, "knn_errado_lr_certo": c, "p_valor": p}]
).to_csv(RESULTS_DIR / "mcnemar.csv", index=False)


# ------ 4) Ajuste de limiar a partir de predições OOF do treino ------
print("\n4) LIMIAR ESCOLHIDO EM PREDIÇÕES OOF DO TREINO")
linhas = []
for nome, modelo, X_tr, y_tr, X_te, y_te, prob_te in [
    (
        "KNN",
        KNeighborsClassifier(n_neighbors=best_k),
        Xk_tr,
        yk_tr,
        Xk_te,
        yk_te,
        prob_knn,
    ),
    (
        "LogReg",
        LogisticRegression(C=best_c, max_iter=1000),
        Xl_tr,
        yl_tr,
        Xl_te,
        yl_te,
        prob_lr,
    ),
]:
    oof = cross_val_predict(
        modelo, X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    p_arr, r_arr, t = precision_recall_curve(y_tr, oof)
    f1_arr = 2 * p_arr[:-1] * r_arr[:-1] / np.maximum(p_arr[:-1] + r_arr[:-1], 1e-12)
    limiar = t[f1_arr.argmax()]
    yhat = (prob_te >= limiar).astype(int)
    linhas.append(
        {
            "modelo": nome,
            "limiar": limiar,
            "f1_oof_treino": f1_arr.max(),
            **metricas(y_te, yhat, prob_te),
        }
    )
lim = pd.DataFrame(linhas).round(4)
lim.to_csv(RESULTS_DIR / "ajuste_limiar.csv", index=False)
print(lim.to_string(index=False))

# ------ 5) Sensibilidade: k no KNN, C na LogReg ------
print("\n5) SENSIBILIDADE DE HIPERPARÂMETROS")
k_curve = pd.DataFrame(
    [
        {
            "modelo": "KNN",
            "parametro": "n_neighbors",
            "valor": k,
            "f1": k_scores[k]["test_f1"].mean(),
            "pr_auc": k_scores[k]["test_average_precision"].mean(),
        }
        for k in k_scores
    ]
)
c_curve = pd.DataFrame(
    [
        {
            "modelo": "LogReg",
            "parametro": "C",
            "valor": c,
            "f1": c_scores[c]["test_f1"].mean(),
            "pr_auc": c_scores[c]["test_average_precision"].mean(),
        }
        for c in c_scores
    ]
)
pd.concat([k_curve, c_curve]).round(4).to_csv(
    RESULTS_DIR / "sensibilidade.csv", index=False
)
print(k_curve.round(4).to_string(index=False))
print()
print(c_curve.round(4).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")

# --- KNN: apenas os k realmente testados (1, 3, 5, ...), com hastes verticais ---
ax = axes[0]
ks = k_curve["valor"].to_numpy()
y_f1 = k_curve["f1"].to_numpy()
y_pr = k_curve["pr_auc"].to_numpy()
ymin = min(y_f1.min(), y_pr.min()) * 0.95

ax.vlines(ks, ymin, y_f1, color="#2a6fbb", alpha=0.6, linewidth=1.2)
ax.vlines(
    ks, ymin, y_pr, color="#e08a2e", alpha=0.6, linewidth=1.2, linestyles="dashed"
)
ax.plot(ks, y_f1, "o", color="#2a6fbb", markersize=6, label="F1")
ax.plot(ks, y_pr, "s", color="#e08a2e", markersize=6, label="PR-AUC")
ax.set_xticks(ks)
ax.set_xticklabels([str(k) for k in ks])
ax.set_ylim(ymin, max(y_f1.max(), y_pr.max()) * 1.02)
ax.set(title="KNN — variação em k", xlabel="n_neighbors", ylabel="média 10 folds")
ax.grid(alpha=0.25)
ax.legend()

# --- LogReg: mantém a linha contínua, eixo log ---
ax = axes[1]
ax.plot(c_curve["valor"], c_curve["f1"], "o-", color="#2a6fbb", label="F1")
ax.plot(c_curve["valor"], c_curve["pr_auc"], "s--", color="#e08a2e", label="PR-AUC")
ax.set(
    title="LogReg — variação em C",
    xlabel="C",
    ylabel="média 10 folds",
    xscale="log",
)
ax.grid(alpha=0.25)
ax.legend()

fig.savefig(RESULTS_DIR / "sensibilidade.png", dpi=170)
plt.close(fig)

# ------ 6) Curvas ROC e Precision-Recall no teste ------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
for nome, y_te, prob, cor in [
    ("KNN", yk_te, prob_knn, "#2a6fbb"),
    ("LogReg", yl_te, prob_lr, "#e08a2e"),
]:
    fpr, tpr, _ = roc_curve(y_te, prob)
    axes[0].plot(
        fpr, tpr, color=cor, label=f"{nome}  (AUC={roc_auc_score(y_te, prob):.3f})"
    )
    p_arr, r_arr, _ = precision_recall_curve(y_te, prob)
    axes[1].plot(
        r_arr,
        p_arr,
        color=cor,
        label=f"{nome}  (AP={average_precision_score(y_te, prob):.3f})",
    )
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.3)
axes[0].set(title="ROC", xlabel="FPR", ylabel="TPR")
axes[0].grid(alpha=0.25)
axes[0].legend()
axes[1].set(title="Precision-Recall", xlabel="Recall", ylabel="Precision")
axes[1].grid(alpha=0.25)
axes[1].legend()
fig.savefig(RESULTS_DIR / "curvas_roc_pr.png", dpi=170)
plt.close(fig)

# ------ 7) Importância por permutação (teste, queda na PR-AUC) ------
print("\n6) IMPORTÂNCIA POR PERMUTAÇÃO (teste, queda na PR-AUC)")
imp_knn = permutation_importance(
    knn,
    Xk_te,
    yk_te,
    scoring="average_precision",
    n_repeats=20,
    random_state=SEED,
    n_jobs=-1,
)
imp_lr = permutation_importance(
    lr,
    Xl_te,
    yl_te,
    scoring="average_precision",
    n_repeats=20,
    random_state=SEED,
    n_jobs=-1,
)
imp_knn_s = pd.Series(imp_knn.importances_mean, index=Xk_te.columns)
imp_lr_s = pd.Series(imp_lr.importances_mean, index=Xl_te.columns)
imp = pd.DataFrame(
    {
        "KNN": imp_knn_s,
        "LogReg": imp_lr_s.reindex(imp_knn_s.index),
    }
).fillna(0)
imp["media"] = imp[["KNN", "LogReg"]].mean(axis=1)
imp = imp.sort_values("media", ascending=False)
imp.round(4).to_csv(RESULTS_DIR / "importancia_permutacao.csv", index_label="atributo")
print(imp.head(10).round(4).to_string())

fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
top = imp.head(10).drop(columns="media").iloc[::-1]
top.plot.barh(ax=ax, color=["#2a6fbb", "#e08a2e"])
ax.set(
    title="Importância por permutação (top 10, queda na PR-AUC)",
    xlabel="Queda média na PR-AUC",
)
fig.savefig(RESULTS_DIR / "importancia_permutacao.png", dpi=170)
plt.close(fig)

# coeficientes da LogReg (interpretabilidade)
coef = pd.DataFrame({"atributo": Xl_tr.columns, "coef": lr.coef_[0]})
coef["abs_coef"] = coef["coef"].abs()
coef.sort_values("abs_coef", ascending=False).round(4).to_csv(
    RESULTS_DIR / "lr_coeficientes.csv", index=False
)

# ------ 8) Sem PageValues (checagem de robustez) ------
print("\n7) SEM PageValues")
linhas = []
for nome, modelo, X_tr, y_tr, X_te, y_te in [
    ("KNN", KNeighborsClassifier(n_neighbors=best_k), Xk_tr, yk_tr, Xk_te, yk_te),
    ("LogReg", LogisticRegression(C=best_c, max_iter=1000), Xl_tr, yl_tr, Xl_te, yl_te),
]:
    cols = [c for c in X_tr.columns if c != "PageValues"]
    m = clone(modelo).fit(X_tr[cols], y_tr)
    prob = m.predict_proba(X_te[cols])[:, 1]
    yhat = m.predict(X_te[cols])
    linhas.append({"modelo": nome, **metricas(y_te, yhat, prob)})
sem_pv = pd.DataFrame(linhas).round(4)
sem_pv.to_csv(RESULTS_DIR / "sem_pagevalues.csv", index=False)
print(sem_pv.to_string(index=False))

print("\nConcluído. Artefatos em:", RESULTS_DIR)
