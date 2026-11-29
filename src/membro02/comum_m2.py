"""Funções compartilhadas pelos experimentos de Árvore de Decisão e Random Forest."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "data" / "online_shoppers_intention.csv"
RESULTS_DIR = BASE_DIR / "results" / "membro02"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
TEST_SIZE = 0.20
CATEGORICOS = ["Month", "OperatingSystems", "Browser", "Region",
               "TrafficType", "VisitorType"]
METRICAS_CV = {"acuracia": "accuracy", "acuracia_balanceada": "balanced_accuracy",
               "precisao": "precision", "revocacao": "recall", "f1": "f1",
               "roc_auc": "roc_auc", "pr_auc": "average_precision"}


def carregar_dados():
    """Remove duplicatas exatas e converte os booleanos para 0/1."""
    df = pd.read_csv(DATA_PATH).drop_duplicates()
    X = df.drop(columns="Revenue")
    X["Weekend"] = X["Weekend"].astype(int)
    y = df["Revenue"].astype(int)
    return X, y


def dividir(X, y):
    """Holdout estratificado (80/20). O índice é o número da linha no CSV (a partir de 0)."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)


def montar_pipeline(modelo, colunas):
    """One-hot nos nominais; os demais atributos passam sem alteração (sem escala)."""
    nominais = [c for c in CATEGORICOS if c in colunas]
    pre = ColumnTransformer(
        [("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominais)],
        remainder="passthrough", verbose_feature_names_out=False)
    return Pipeline([("pre", pre), ("modelo", clone(modelo))])


def validacao_cruzada(pipe, X, y):
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    return cross_validate(pipe, X, y, cv=cv, scoring=METRICAS_CV,
                          return_train_score=True, n_jobs=-1)


def medidas(y_real, y_pred, prob):
    vn, fp, fn, vp = confusion_matrix(y_real, y_pred, labels=[0, 1]).ravel()
    return {"acuracia": accuracy_score(y_real, y_pred),
            "acuracia_balanceada": balanced_accuracy_score(y_real, y_pred),
            "precisao": precision_score(y_real, y_pred, zero_division=0),
            "revocacao": recall_score(y_real, y_pred),
            "especificidade": vn / (vn + fp),
            "f1": f1_score(y_real, y_pred),
            "roc_auc": roc_auc_score(y_real, prob),
            "pr_auc": average_precision_score(y_real, prob),
            "VN": vn, "FP": fp, "FN": fn, "VP": vp}


def plotar_matrizes(matrizes, arquivo, titulo):
    """matrizes: {nome: (VN, FP, FN, VP)}. Cor = proporção dentro da classe real."""
    fig, axes = plt.subplots(1, len(matrizes), figsize=(4.2 * len(matrizes), 3.9),
                             layout="constrained")
    for ax, (nome, (vn, fp, fn, vp)) in zip(axes, matrizes.items()):
        m = [[vn, fp], [fn, vp]]
        prop = [[v / sum(linha) for v in linha] for linha in m]
        ax.imshow(prop, cmap="Blues", vmin=0, vmax=1)
        rotulos = [["VN", "FP"], ["FN", "VP"]]
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{rotulos[i][j]} = {m[i][j]}\n({prop[i][j]:.1%})",
                        ha="center", va="center", fontsize=10,
                        color="white" if prop[i][j] > 0.55 else "black")
        ax.set_xticks([0, 1], ["Não compra", "Compra"])
        ax.set_yticks([0, 1], ["Não compra", "Compra"])
        ax.set_xlabel("Classe prevista")
        ax.set_ylabel("Classe real")
        ax.set_title(nome, fontsize=11)
    fig.suptitle(titulo)
    fig.savefig(RESULTS_DIR / arquivo, dpi=170)
    plt.close(fig)


def executar_experimento(configs, prefixo, titulo):
    """Avalia cada configuração por CV (no treino) e no conjunto de teste."""
    X, y = carregar_dados()
    X_tr, X_te, y_tr, y_te = dividir(X, y)
    linhas_cv, linhas_te, matrizes, folds = [], [], {}, []
    for nome, modelo in configs.items():
        cv = validacao_cruzada(montar_pipeline(modelo, X.columns), X_tr, y_tr)
        linha = {"config": nome}
        for m in METRICAS_CV:
            linha[f"{m}_media"] = cv[f"test_{m}"].mean()
            linha[f"{m}_dp"] = cv[f"test_{m}"].std(ddof=1)
        linha["f1_treino_media"] = cv["train_f1"].mean()
        linhas_cv.append(linha)
        folds += [{"config": nome, "fold": i + 1, "f1": v} for i, v in enumerate(cv["test_f1"])]

        pipe = montar_pipeline(modelo, X.columns).fit(X_tr, y_tr)
        res = medidas(y_te, pipe.predict(X_te), pipe.predict_proba(X_te)[:, 1])
        res["f1_treino"] = f1_score(y_tr, pipe.predict(X_tr))
        if hasattr(pipe["modelo"], "get_depth"):
            res["profundidade"] = pipe["modelo"].get_depth()
            res["folhas"] = pipe["modelo"].get_n_leaves()
        linhas_te.append({"config": nome, **res})
        matrizes[nome] = (res["VN"], res["FP"], res["FN"], res["VP"])

    cv_df, te_df = pd.DataFrame(linhas_cv), pd.DataFrame(linhas_te)
    cv_df.round(4).to_csv(RESULTS_DIR / f"{prefixo}_validacao_cruzada.csv", index=False)
    te_df.round(4).to_csv(RESULTS_DIR / f"{prefixo}_teste.csv", index=False)
    pd.DataFrame(folds).to_csv(RESULTS_DIR / f"{prefixo}_f1_por_fold.csv", index=False)
    plotar_matrizes(matrizes, f"{prefixo}_matrizes_confusao.png", titulo)

    with pd.option_context("display.width", 200, "display.max_columns", 40):
        print("\nVALIDAÇÃO CRUZADA (10 folds, só treino)")
        print(cv_df.set_index("config").T.round(4))
        print("\nTESTE (20%)")
        print(te_df.set_index("config").T.round(4))