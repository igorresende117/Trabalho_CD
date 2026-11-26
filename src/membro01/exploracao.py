from pathlib import Path
import pandas as pd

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