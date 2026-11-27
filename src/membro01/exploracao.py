#COMMIT 1:
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

#Define o caminho da base a partir da raiz do projeto e carrega o CSV para a memória
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "data" / "online_shoppers_intention.csv"
df = pd.read_csv(DATA_PATH)

#Exibe o total de sessões (linhas) e de colunas da base
print("1. DIMENSÕES:")
print(f"Instâncias: {df.shape[0]} | Colunas totais: {df.shape[1]}")

#Mostra os tipos de dados reconhecidos pelo pandas (alguns inteiros representam categorias)
print("\n2. TIPOS DE DADOS:")
print(df.dtypes)

#Verifica a existência de valores nulos e de registros exatamente duplicados
print("\n3. QUALIDADE (AUSENTES E DUPLICATAS):")
print(f"Valores ausentes: {df.isnull().sum().sum()}")
print(f"Linhas duplicadas: {df.duplicated().sum()}")

#Calcula a frequência absoluta e percentual da variável-alvo para avaliar o desbalanceamento
print("\n4. DISTRIBUIÇÃO DA CLASSE ALVO (Revenue):")
contagem = df["Revenue"].value_counts()
proporcao = df["Revenue"].value_counts(normalize=True) * 100
print(pd.DataFrame({"Quantidade": contagem, "Porcentagem (%)": proporcao.round(2)}))

#COMMIT 2:
#Separa os atributos pelo papel conceitual real (10 numéricos vs. 7 categóricos codificados)
atributos_numericos = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues", "SpecialDay"
]

atributos_categoricos = [
    "Month", "OperatingSystems", "Browser",
    "Region", "TrafficType", "VisitorType", "Weekend"
]

#Calcula medidas de tendência central e dispersão para os atributos numéricos
print("\n5. ESTATÍSTICAS DESCRITIVAS (ATRIBUTOS NUMÉRICOS):")
resumo_num = df[atributos_numericos].describe().T[["mean", "std", "min", "50%", "max"]]
resumo_num.columns = ["Média", "Desvio Padrão", "Mínimo", "Mediana", "Máximo"]
print(resumo_num.round(2))

#Verifica a quantidade de categorias distintas e os valores mais frequentes nos atributos categóricos
print("\n6. CARDINALIDADE E MODA (ATRIBUTOS CATEGÓRICOS):")
for col in atributos_categoricos:
    qtd_unicos = df[col].nunique()
    mais_frequente = df[col].mode()[0]
    freq_pct = (df[col].value_counts(normalize=True).iloc[0]) * 100
    print(f"{col}: {qtd_unicos} categorias | Mais frequente: {mais_frequente} ({freq_pct:.1f}%)")

#Cria a pasta de saída para salvar as tabelas e gráficos da análise exploratória
RESULTS_DIR = BASE_DIR / "results" / "membro01"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

#Compara a mediana dos atributos numéricos entre sessões sem compra e com compra
print("\n7. MEDIANA DOS ATRIBUTOS NUMÉRICOS POR CLASSE (Revenue):")
medianas_classe = df.groupby("Revenue")[atributos_numericos].median().T.round(2)
print(medianas_classe)

#Salva as tabelas descritivas em CSV para consulta e uso no relatório
resumo_num.round(2).to_csv(RESULTS_DIR / "estatisticas_numericas.csv")
medianas_classe.to_csv(RESULTS_DIR / "medianas_por_classe.csv")

#Gera e salva o gráfico de barras da distribuição da variável-alvo
fig, ax = plt.subplots(figsize=(6, 4))
labels = ["Não Comprou (False)", "Comprou (True)"]
barras = ax.bar(labels, contagem.values, color=["#4C72B0", "#55A868"], width=0.5)
ax.set_title("Distribuição da Variável-Alvo (Revenue)")
ax.set_ylabel("Quantidade de Sessões")
ax.set_ylim(0, contagem.max() * 1.15)
for barra in barras:
    altura = barra.get_height()
    pct = (altura / len(df)) * 100
    ax.text(barra.get_x() + barra.get_width() / 2, altura + 150, f"{altura} ({pct:.1f}%)", ha="center")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "01_distribuicao_revenue.png", dpi=150)
plt.close()

#Gera e salva os gráficos da taxa de conversão (%) por mês e por tipo de visitante
ordem_meses = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
taxa_mes = (pd.crosstab(df["Month"], df["Revenue"], normalize="index")[True] * 100).reindex(ordem_meses)
taxa_visitante = pd.crosstab(df["VisitorType"], df["Revenue"], normalize="index")[True] * 100

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].bar(taxa_mes.index, taxa_mes.values, color="#4C72B0")
axes[0].set_title("Taxa de Compra (%) por Mês")
axes[0].set_ylabel("Conversão (%)")
axes[0].set_ylim(0, 30)

axes[1].bar(taxa_visitante.index, taxa_visitante.values, color="#55A868", width=0.5)
axes[1].set_title("Taxa de Compra (%) por Tipo de Visitante")
axes[1].set_ylim(0, 30)

plt.tight_layout()
plt.savefig(RESULTS_DIR / "02_conversao_mes_visitante.png", dpi=150)
plt.close()

print("\n8. ARQUIVOS SALVOS EM:", RESULTS_DIR)

#Calcula a matriz de correlação de Pearson entre os atributos numéricos e salva em CSV
print("\n9. MATRIZ DE CORRELAÇÃO (ATRIBUTOS NUMÉRICOS):")
correlacao = df[atributos_numericos].corr().round(2)
correlacao.to_csv(RESULTS_DIR / "correlacao_numericas.csv")
print("Pares com correlação forte (|r| >= 0.60):")
for i in range(len(atributos_numericos)):
    for j in range(i + 1, len(atributos_numericos)):
        valor_r = correlacao.iloc[i, j]
        if abs(valor_r) >= 0.60:
            print(f"- {atributos_numericos[i]} x {atributos_numericos[j]}: {valor_r}")

#Gera e salva o mapa de calor da matriz de correlação
fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(correlacao, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(atributos_numericos)))
ax.set_yticks(range(len(atributos_numericos)))
ax.set_xticklabels(atributos_numericos, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(atributos_numericos, fontsize=8)
for i in range(len(atributos_numericos)):
    for j in range(len(atributos_numericos)):
        ax.text(j, i, f"{correlacao.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if abs(correlacao.iloc[i, j]) > 0.6 else "black")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.set_title("Matriz de Correlação (Atributos Numéricos)")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "03_correlacao_numericas.png", dpi=150)
plt.close()

#Gera e salva boxplots comparando a distribuição das principais métricas por classe
cols_boxplot = ["PageValues", "ExitRates", "BounceRates", "ProductRelated_Duration"]
fig, axes = plt.subplots(1, 4, figsize=(13, 4))
for idx, col in enumerate(cols_boxplot):
    dados_false = df[df["Revenue"] == False][col]
    dados_true = df[df["Revenue"] == True][col]
    axes[idx].boxplot([dados_false, dados_true], showfliers=False)
    axes[idx].set_xticks([1, 2])
    axes[idx].set_xticklabels(["Não (False)", "Sim (True)"])
    axes[idx].set_title(col, fontsize=10)
plt.suptitle("Distribuição por Classe (sem outliers extremos na escala)", fontsize=11)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "04_boxplots_principais.png", dpi=150)
plt.close()

print("\n10. GRÁFICOS DE CORRELAÇÃO E BOXPLOTS SALVOS EM:", RESULTS_DIR)

#Analisa o perfil das 125 linhas duplicadas e verifica categorias raras nos categóricos codificados
print("\n11. PERFIL DAS DUPLICATAS E CATEGORIAS RARAS:")
duplicadas = df[df.duplicated()]
print("Distribuição de Revenue nas duplicadas:", duplicadas["Revenue"].value_counts().to_dict())

for col in ["OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType"]:
    freq = df[col].value_counts()
    raras = (freq < 10).sum()
    print(f"{col}: {df[col].nunique()} categorias | Com menos de 10 ocorrências: {raras}")

#Gera e salva uma tabela-resumo estrutural de todos os atributos para o relatório
resumo_atributos = pd.DataFrame({
    "Atributo": df.columns,
    "Tipo_Pandas": df.dtypes.astype(str).values,
    "Valores_Unicos": [df[c].nunique() for c in df.columns],
    "Ausentes": df.isnull().sum().values
})
resumo_atributos.to_csv(RESULTS_DIR / "resumo_atributos.csv", index=False)
print("\n12. TABELA RESUMO DOS ATRIBUTOS SALVA EM:", RESULTS_DIR / "resumo_atributos.csv")