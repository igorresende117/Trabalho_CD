from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    MaxAbsScaler,
    PowerTransformer,
    QuantileTransformer,
)

# ------ Abrir o arquivo ------
# Usa o caminho relativo ao arquivo
DATA_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "online_shoppers_intention.csv"
)

df = pd.read_csv(DATA_PATH)

# ------ Pré processamento ------
df = df.drop_duplicates()  # remover duplicatas
df = df.loc[:, df.nunique() > 1]  # remover colunas todos valores iguais
df = df.replace({"TRUE": 1, "FALSE": 0})  # texto p/ int

# encontrar valores ausentes
missing = df.isna().sum()
print(missing[missing > 0].sort_values(ascending=False))

# One hot encoding
categorical_cols = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
]

df_one_hot = pd.get_dummies(df, columns=categorical_cols, dtype=int)

# --- Normalizacao ---
# Cria tabelas com tipos diferentes para testes
num_cols = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]
other_cols = [c for c in df_one_hot.columns if c not in num_cols]

scalers = {
    "standard": StandardScaler(),
    "minmax": MinMaxScaler(),
    "robust": RobustScaler(),
    "maxabs": MaxAbsScaler(),
}

dfs = {}

# Aplica metodos de normalizacao definidos em scalers
for name, scaler in scalers.items():
    scaled = scaler.fit_transform(df_one_hot[num_cols])
    scaled_df = pd.DataFrame(scaled, columns=num_cols, index=df_one_hot.index)
    dfs[name] = pd.concat([df_one_hot[other_cols], scaled_df], axis=1)


print(df.iloc[0].tolist())
print(df_one_hot.iloc[0].tolist())
