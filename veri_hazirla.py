import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def veriyi_getir(dosya_yolu="veri/neo_asteroids.csv"):
    df = pd.read_csv(dosya_yolu, low_memory=False)

    # Hedef degisken donusumu (Y -> 1, N -> 0)
    df = df.dropna(subset=["pha"]).copy()
    df["pha"] = df["pha"].map({"Y": 1, "N": 0})
    df = df.dropna(subset=["pha"])

    # Veri sizintisi (MOID) ve kimlik sutunlarini cikar
    sizinti_ve_id = ["moid", "moid_ld", "spkid", "full_name", "pdes", "name", "id", "neo"]
    silinecekler = [c for c in sizinti_ve_id if c in df.columns]
    df = df.drop(columns=silinecekler)

    X = df.drop(columns=["pha"])
    y = df["pha"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    return X_train, X_test, y_train, y_test


def on_isleyici_olustur(X_train, olcekle=True):
    sayisal_sutunlar = X_train.select_dtypes(include=["number"]).columns.tolist()
    kategorik_sutunlar = X_train.select_dtypes(exclude=["number"]).columns.tolist()

    sayisal_adimlar = [("imputer", KNNImputer(n_neighbors=5))]
    if olcekle:
        sayisal_adimlar.append(("scaler", StandardScaler()))

    sayisal_hat = Pipeline(steps=sayisal_adimlar)

    kategorik_hat = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(sparse_output=False, handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", sayisal_hat, sayisal_sutunlar),
        ("cat", kategorik_hat, kategorik_sutunlar)
    ])
    return preprocessor