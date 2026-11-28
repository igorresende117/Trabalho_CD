"""Análises complementares: teste pareado, limiar, sensibilidade, PageValues e importância."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import export_text, plot_tree

from comum_m2 import (RESULTS_DIR, SEED, carregar_dados, dividir, medidas,
                      montar_pipeline, validacao_cruzada)
from modelo01_m2 import CONFIGS as AD
from modelo02_m2 import CONFIGS as RF

CONFIGS = {**AD, **RF}
X, y = carregar_dados()
X_tr, X_te, y_tr, y_te = dividir(X, y)

# Resumo da divisão, para o grupo usar a mesma partição
divisao = pd.DataFrame({"linha_csv": X.index})
divisao["conjunto"] = np.where(divisao.linha_csv.isin(X_te.index), "teste", "treino")
divisao.to_csv(RESULTS_DIR / "divisao_treino_teste.csv", index=False)
for nome, alvo in [("base", y), ("treino", y_tr), ("teste", y_te)]:
    print(f"{nome}: {len(alvo)} instâncias, {alvo.sum()} compras ({alvo.mean():.2%})")
bruto = pd.read_csv(RESULTS_DIR.parents[1] / "data" / "online_shoppers_intention.csv")
print("duplicatas removidas por classe:", bruto[bruto.duplicated()].Revenue.value_counts().to_dict())
print("colunas após one-hot:", montar_pipeline(AD["AD1"], X.columns)[:-1].fit_transform(X_tr).shape[1])
print(f"baseline 'nunca compra' no teste: acurácia {1 - y_te.mean():.4f}")

print("\n1) COMPARAÇÃO PAREADA (mesmos 10 folds do treino)")
cvs = {n: validacao_cruzada(montar_pipeline(m, X.columns), X_tr, y_tr) for n, m in CONFIGS.items()}
linhas = []
for a, b in [("RF3", "AD2"), ("RF3", "AD3"), ("RF2", "AD2")]:
    for metrica in ["f1", "pr_auc", "roc_auc"]:
        d = cvs[a][f"test_{metrica}"] - cvs[b][f"test_{metrica}"]
        linhas.append({"comparacao": f"{a} - {b}", "medida": metrica, "diferenca_media": d.mean(),
                       "folds_a_favor_do_primeiro": int((d > 0).sum()),
                       "p_wilcoxon": wilcoxon(d).pvalue})
pareado = pd.DataFrame(linhas)
pareado.round(4).to_csv(RESULTS_DIR / "comparacao_pareada.csv", index=False)
print(pareado.round(4).to_string(index=False))

print("\n2) LIMIAR escolhido só com predições out-of-fold do treino")
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
linhas = []
for nome in ["AD2", "AD3", "RF2", "RF3"]:
    pipe = montar_pipeline(CONFIGS[nome], X.columns)
    oof = cross_val_predict(pipe, X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    p, r, t = precision_recall_curve(y_tr, oof)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    limiar = t[f1.argmax()]
    prob = pipe.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    res = medidas(y_te, (prob >= limiar).astype(int), prob)
    linhas.append({"config": nome, "limiar": limiar, "f1_oof_treino": f1.max(), **res})
limiares = pd.DataFrame(linhas)
limiares.round(4).to_csv(RESULTS_DIR / "ajuste_limiar.csv", index=False)
print(limiares[["config", "limiar", "f1_oof_treino", "precisao", "revocacao", "f1", "FP", "FN"]].round(4).to_string(index=False))

print("\n3) SENSIBILIDADE (CV no treino)")
def curva(base, parametro, valores):
    linhas = []
    for v in valores:
        r = validacao_cruzada(montar_pipeline(clone(base).set_params(**{parametro: v}), X.columns), X_tr, y_tr)
        linhas.append({"parametro": parametro, "valor": str(v), "f1_treino": r["train_f1"].mean(),
                       "f1_validacao": r["test_f1"].mean(), "pr_auc_validacao": r["test_pr_auc"].mean()})
    return pd.DataFrame(linhas)

prof = curva(AD["AD2"], "max_depth", [2, 3, 4, 5, 6, 8, 10, 15, 20])
arvores = curva(RF["RF3"], "n_estimators", [10, 25, 50, 100, 200, 300, 500])
pd.concat([prof, arvores]).round(4).to_csv(RESULTS_DIR / "sensibilidade_parametros.csv", index=False)
print(prof.round(4).to_string(index=False)); print(arvores.round(4).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
for ax, df, titulo, rotulo in [
        (axes[0], prof, "Árvore (min_samples_leaf=20)", "max_depth"),
        (axes[1], arvores, "Random Forest (configuração RF3)", "n_estimators")]:
    ax.plot(df.valor, df.f1_treino, "o--", color="#8a8a8a", label="F1 no treino")
    ax.plot(df.valor, df.f1_validacao, "o-", color="#2a6fbb", label="F1 na validação")
    ax.set(title=titulo, xlabel=rotulo, ylabel="F1 (média de 10 folds)")
    ax.grid(alpha=.25); ax.legend()
fig.savefig(RESULTS_DIR / "sensibilidade_parametros.png", dpi=170); plt.close(fig)

print("\n4) SEM PageValues")
colunas = [c for c in X.columns if c != "PageValues"]
linhas = []
for nome, modelo in CONFIGS.items():
    r = validacao_cruzada(montar_pipeline(modelo, colunas), X_tr[colunas], y_tr)
    pipe = montar_pipeline(modelo, colunas).fit(X_tr[colunas], y_tr)
    res = medidas(y_te, pipe.predict(X_te[colunas]), pipe.predict_proba(X_te[colunas])[:, 1])
    linhas.append({"config": nome, "f1_cv": r["test_f1"].mean(), "pr_auc_cv": r["test_pr_auc"].mean(), **res})
sem_pv = pd.DataFrame(linhas)
sem_pv.round(4).to_csv(RESULTS_DIR / "sem_pagevalues.csv", index=False)
print(sem_pv[["config", "f1_cv", "pr_auc_cv", "precisao", "revocacao", "f1", "roc_auc", "pr_auc"]].round(4).to_string(index=False))

print("\n5) IMPORTÂNCIA POR PERMUTAÇÃO (teste, queda na PR-AUC)")
tabelas = {}
for nome in ["AD2", "RF3"]:
    pipe = montar_pipeline(CONFIGS[nome], X.columns).fit(X_tr, y_tr)
    imp = permutation_importance(pipe, X_te, y_te, scoring="average_precision",
                                 n_repeats=20, random_state=SEED, n_jobs=-1)
    tabelas[nome] = pd.Series(imp.importances_mean, index=X.columns)
    if nome == "AD2":
        nomes = list(pipe["pre"].get_feature_names_out())
        (RESULTS_DIR / "arvore_AD2_regras.txt").write_text(
            export_text(pipe["modelo"], feature_names=nomes, show_weights=True), encoding="utf-8")
        fig, ax = plt.subplots(figsize=(15, 6), layout="constrained")
        plot_tree(pipe["modelo"], max_depth=2, feature_names=nomes,
                  class_names=["Não compra", "Compra"], filled=True, rounded=True,
                  proportion=False, fontsize=9, ax=ax)
        ax.set_title("AD2: três primeiros níveis (a árvore completa tem profundidade 5)")
        fig.savefig(RESULTS_DIR / "arvore_AD2_topo.png", dpi=150); plt.close(fig)
        print(export_text(pipe["modelo"], feature_names=nomes, max_depth=2, show_weights=True))
imp = pd.DataFrame(tabelas).sort_values("RF3", ascending=False)
imp.round(4).to_csv(RESULTS_DIR / "importancia_permutacao.csv", index_label="atributo")
print(imp.head(8).round(4))
fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
imp.head(8).iloc[::-1].plot.barh(ax=ax, color=["#e08a2e", "#2a6fbb"])
ax.set(title="Importância por permutação: 8 principais atributos", xlabel="Queda média na PR-AUC (teste)")
fig.savefig(RESULTS_DIR / "importancia_permutacao.png", dpi=170); plt.close(fig)
