# flake8: noqa: E501
#
# En este dataset se desea pronosticar el default (pago) del cliente el próximo
# mes a partir de 23 variables explicativas.
#
#   LIMIT_BAL: Monto del credito otorgado. Incluye el credito individual y el
#              credito familiar (suplementario).
#         SEX: Genero (1=male; 2=female).
#   EDUCATION: Educacion (0=N/A; 1=graduate school; 2=university; 3=high school; 4=others).
#    MARRIAGE: Estado civil (0=N/A; 1=married; 2=single; 3=others).
#         AGE: Edad (years).
#       PAY_0: Historia de pagos pasados. Estado del pago en septiembre, 2005.
#       PAY_2: Historia de pagos pasados. Estado del pago en agosto, 2005.
#       PAY_3: Historia de pagos pasados. Estado del pago en julio, 2005.
#       PAY_4: Historia de pagos pasados. Estado del pago en junio, 2005.
#       PAY_5: Historia de pagos pasados. Estado del pago en mayo, 2005.
#       PAY_6: Historia de pagos pasados. Estado del pago en abril, 2005.
#   BILL_AMT1: Historia de pagos pasados. Monto a pagar en septiembre, 2005.
#   BILL_AMT2: Historia de pagos pasados. Monto a pagar en agosto, 2005.
#   BILL_AMT3: Historia de pagos pasados. Monto a pagar en julio, 2005.
#   BILL_AMT4: Historia de pagos pasados. Monto a pagar en junio, 2005.
#   BILL_AMT5: Historia de pagos pasados. Monto a pagar en mayo, 2005.
#   BILL_AMT6: Historia de pagos pasados. Monto a pagar en abril, 2005.
#    PAY_AMT1: Historia de pagos pasados. Monto pagado en septiembre, 2005.
#    PAY_AMT2: Historia de pagos pasados. Monto pagado en agosto, 2005.
#    PAY_AMT3: Historia de pagos pasados. Monto pagado en julio, 2005.
#    PAY_AMT4: Historia de pagos pasados. Monto pagado en junio, 2005.
#    PAY_AMT5: Historia de pagos pasados. Monto pagado en mayo, 2005.
#    PAY_AMT6: Historia de pagos pasados. Monto pagado en abril, 2005.
#
# La variable "default payment next month" corresponde a la variable objetivo.
#
# El dataset ya se encuentra dividido en conjuntos de entrenamiento y prueba
# en la carpeta "files/input/".
#
# Los pasos que debe seguir para la construcción de un modelo de
# clasificación están descritos a continuación.
#
#
# Paso 1.
# Realice la limpieza de los datasets:
# - Renombre la columna "default payment next month" a "default".
# - Remueva la columna "ID".
# - Elimine los registros con informacion no disponible.
# - Para la columna EDUCATION, valores > 4 indican niveles superiores
#   de educación, agrupe estos valores en la categoría "others".
#
# Renombre la columna "default payment next month" a "default"
# y remueva la columna "ID".
#
#
# Paso 2.
# Divida los datasets en x_train, y_train, x_test, y_test.
#
#
# Paso 3.
# Cree un pipeline para el modelo de clasificación. Este pipeline debe
# contener las siguientes capas:
# - Transforma las variables categoricas usando el método
#   one-hot-encoding.
# - Escala las demas variables al intervalo [0, 1].
# - Selecciona las K mejores caracteristicas.
# - Ajusta un modelo de regresion logistica.
#
#
# Paso 4.
# Optimice los hiperparametros del pipeline usando validación cruzada.
# Use 10 splits para la validación cruzada. Use la función de precision
# balanceada para medir la precisión del modelo.
#
#
# Paso 5.
# Guarde el modelo (comprimido con gzip) como "files/models/model.pkl.gz".
# Recuerde que es posible guardar el modelo comprimido usanzo la libreria gzip.
#
#
# Paso 6.
# Calcule las metricas de precision, precision balanceada, recall,
# y f1-score para los conjuntos de entrenamiento y prueba.
# Guardelas en el archivo files/output/metrics.json. Cada fila
# del archivo es un diccionario con las metricas de un modelo.
# Este diccionario tiene un campo para indicar si es el conjunto
# de entrenamiento o prueba. Por ejemplo:
#
# {'type': 'metrics', 'dataset': 'train', 'precision': 0.8, 'balanced_accuracy': 0.7, 'recall': 0.9, 'f1_score': 0.85}
# {'type': 'metrics', 'dataset': 'test', 'precision': 0.7, 'balanced_accuracy': 0.6, 'recall': 0.8, 'f1_score': 0.75}
#
#
# Paso 7.
# Calcule las matrices de confusion para los conjuntos de entrenamiento y
# prueba. Guardelas en el archivo files/output/metrics.json. Cada fila
# del archivo es un diccionario con las metricas de un modelo.
# de entrenamiento o prueba. Por ejemplo:
#
# {'type': 'cm_matrix', 'dataset': 'train', 'true_0': {"predicted_0": 15562, "predicte_1": 666}, 'true_1': {"predicted_0": 3333, "predicted_1": 1444}}
# {'type': 'cm_matrix', 'dataset': 'test', 'true_0': {"predicted_0": 15562, "predicte_1": 650}, 'true_1': {"predicted_0": 2490, "predicted_1": 1420}}
#

import gzip
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np  
import pandas as pd  
from sklearn.compose import ColumnTransformer  
from sklearn.feature_selection import SelectKBest, f_classif  
from sklearn.linear_model import LogisticRegression  
from sklearn.metrics import (  
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold  
from sklearn.pipeline import Pipeline  
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler  
from sklearn.feature_selection import SelectKBest, f_regression 

# -------------------------- #
#   Utilidades de archivos   #
# -------------------------- #

def _ensure_io_dirs():
    
    Path("files/input").mkdir(parents=True, exist_ok=True)
    Path("files/output").mkdir(parents=True, exist_ok=True)
    Path("files/models").mkdir(parents=True, exist_ok=True)


def _candidate_paths() -> List[Path]:
    
    base = Path("files/input")
    return [
        base / "train_default_of_credit_card_clients.csv",
        base / "test_default_of_credit_card_clients.csv",
        base / "train_data.csv",
        base / "test_data.csv",
        base / "train_data.csv.zip",
        base / "test_data.csv.zip",
    ]


def _read_csv_or_zip(path: Path) -> pd.DataFrame:
    
    if path.suffix.lower() == ".zip":
        import zipfile
        with zipfile.ZipFile(path, "r") as zf:
            members = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not members:
                raise FileNotFoundError(f"No se encontró un CSV dentro de: {path}")
            with zf.open(members[0]) as f:
                return pd.read_csv(f)
    return pd.read_csv(path)


def load_train_test() -> Tuple[pd.DataFrame, pd.DataFrame]:
    
    _ensure_io_dirs()
    candidates = _candidate_paths()

    train = None
    test = None
    for p in candidates:
        if p.exists() and p.name.lower().startswith("train_"):
            train = _read_csv_or_zip(p)
            break
    for p in candidates:
        if p.exists() and p.name.lower().startswith("test_"):
            test = _read_csv_or_zip(p)
            break

    if train is None or test is None:
        raise FileNotFoundError(
            "No se encontraron datasets de train/test en files/input/. "
            
        )
    return train, test



#PASO 1.       


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    
    df = df.copy()

    # Renombrar target
    if "default payment next month" in df.columns:
        df = df.rename(columns={"default payment next month": "default"})

    # Eliminar ID si existe
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])

    # Normalizar EDUCATION
    if "EDUCATION" in df.columns:
        df.loc[df["EDUCATION"] > 4, "EDUCATION"] = 4

    # Eliminar NAs
    df = df.dropna().reset_index(drop=True)

    return df



#PASO 2. 


def split_xy(
    train_df: pd.DataFrame, test_df: pd.DataFrame, target: str = "default"
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    
    if target not in train_df.columns or target not in test_df.columns:
        raise KeyError(f"No se encontró la columna objetivo '{target}' en train/test")

    y_train = train_df[target].astype(int)
    X_train = train_df.drop(columns=[target])

    y_test = test_df[target].astype(int)
    X_test = test_df.drop(columns=[target])

    return X_train, y_train, X_test, y_test



#PASO 3.


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    
    # Columnas categóricas
    cat_cols = [c for c in ["SEX", "EDUCATION", "MARRIAGE"] if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_cols]

    
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    pre = ColumnTransformer(
        transformers=[
            ("cat", ohe, cat_cols),
            ("num", "passthrough", num_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    pipe = Pipeline(steps=[
        ("pre", pre),
        ("scaler", MinMaxScaler()),
        ("select", SelectKBest(score_func=f_regression, k="all")),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    return pipe



#PASO 4.


def fit_gridsearch(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> GridSearchCV:
    
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    
    param_grid = {
    "select__k": list(range(1, X.shape[1] + 1)),  
    "clf__C": [0.1, 1.0, 10.0],
    "clf__solver": ["liblinear", "lbfgs"],
    "clf__penalty": ["l2"],
    
    }


    gs = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=cv,
        scoring="balanced_accuracy",
        n_jobs=-1,
        verbose=0,
        refit=True,
    )
    gs.fit(X, y)
    return gs


# PASO 5.


def save_model_gz(model: GridSearchCV, path: str = "files/models/model.pkl.gz"):
  
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as f:
        import pickle
        pickle.dump(model, f)



#  PASO 6 y PASO 7. 


def _metrics_dict(y_true, y_pred, dataset: str) -> dict:
    
    return {
        "type": "metrics",
        "dataset": dataset,
        "precision": float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
    }


def _cm_dict(y_true, y_pred, dataset: str) -> dict:
    
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "type": "cm_matrix",
        "dataset": dataset,
        "true_0": {"predicted_0": int(tn), "predicted_1": int(fp)},
        "true_1": {"predicted_0": int(fn), "predicted_1": int(tp)},
    }


def save_metrics_jsonlines(
    y_train, y_train_pred, y_test, y_test_pred, path: str = "files/output/metrics.json"
):
    
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    lines = [
        _metrics_dict(y_train, y_train_pred, "train"),
        _metrics_dict(y_test, y_test_pred, "test"),
        _cm_dict(y_train, y_train_pred, "train"),
        _cm_dict(y_test, y_test_pred, "test"),
    ]
    with open(path, "w", encoding="utf-8") as f:
        for row in lines:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

#main()

def main():
    # Cargar datos
    train_df, test_df = load_train_test()

    # PASO 1. Limpieza
    train_df = clean_dataframe(train_df)
    test_df = clean_dataframe(test_df)

    # PASO 2. Separación de variables (X/y)
    X_train, y_train, X_test, y_test = split_xy(train_df, test_df, target="default")

    # PASO 3. Pipeline 
    pipe = build_pipeline(X_train)

    # PASO 4. GridSearchCV (balanced_accuracy, CV=10)
    gs = fit_gridsearch(pipe, X_train, y_train)

    # Predicciones para métricas
    y_train_pred = gs.predict(X_train)
    y_test_pred = gs.predict(X_test)

    # PASO 5. Guardado del modelo 
    save_model_gz(gs, "files/models/model.pkl.gz")

    # PASO 6 y PASO 7. Guardado
    save_metrics_jsonlines(y_train, y_train_pred, y_test, y_test_pred, "files/output/metrics.json")


if __name__ == "__main__":
    main()