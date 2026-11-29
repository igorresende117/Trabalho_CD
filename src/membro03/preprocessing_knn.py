from pathlib import Path
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# ------ Abrir o arquivo ------
# Usa o caminho relativo ao arquivo
DATA_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "online_shoppers_intention.csv"
)

df = pd.read_csv(DATA_PATH)

# ------ Pré processamento ------
df = df.drop_duplicates()  # remover duplicatas
df = df.loc[:, df.nunique() > 1]  # remover colunas todos valores iguais

# texto p/ int
df = df.replace({"TRUE": 1, "FALSE": 0})
df = df.astype({c: int for c in df.select_dtypes("bool").columns})

# conta quantos valores ausentes
missing = df.isna().sum()
print(missing[missing > 0].sort_values(ascending=False))

# --- Split ---
X = df.drop(columns=["Revenue"])
y = df["Revenue"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- One hot encoding e Normalizacao ---
categorical_cols = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
]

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


preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=int),
            categorical_cols,
        ),
    ],
    remainder="passthrough",
    verbose_feature_names_out=False,
).set_output(transform="pandas")

X_train = preprocessor.fit_transform(X_train)
X_test = preprocessor.transform(X_test)

# --- Salvar ---
OUT_DIR = Path(__file__).resolve().parent / "processados"
OUT_DIR.mkdir(parents=True, exist_ok=True)

X_train.assign(Revenue=y_train).to_csv(OUT_DIR / "knn_train.csv", index=False)
X_test.assign(Revenue=y_test).to_csv(OUT_DIR / "knn_test.csv", index=False)
