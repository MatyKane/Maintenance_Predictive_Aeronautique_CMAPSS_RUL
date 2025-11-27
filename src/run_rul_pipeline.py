# ==========================================================
# Pipeline RUL NASA CMAPSS – 3 modèles
# Random Forest | LSTM | CNN-LSTM
# ==========================================================

import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Conv1D, MaxPooling1D
from tensorflow.keras.callbacks import EarlyStopping

# =========================
# Configuration
# =========================
TRAIN_PATH = "train_FD001.txt"
TEST_PATH  = "test_FD001.txt"
RUL_PATH   = "RUL_FD001.txt"

SEQ_LENGTH = 30
RANDOM_STATE = 42

col_names = (
    ["unit_number", "time_cycles"]
    + ["setting_1", "setting_2", "setting_3"]
    + [f"s{i}" for i in range(1, 22)]
)

# Capteurs retenus (après analyse)
sensor_cols = [
    "s2","s3","s4","s6","s7","s8","s9",
    "s11","s12","s13","s14","s15","s17","s20","s21"
]
setting_cols = ["setting_1", "setting_2"]
feature_cols = setting_cols + sensor_cols


# =========================
# Chargement des données
# =========================
def load_data():
    train_df = pd.read_csv(TRAIN_PATH, sep=r"\s+", header=None, names=col_names)
    test_df  = pd.read_csv(TEST_PATH,  sep=r"\s+", header=None, names=col_names)
    rul_df   = pd.read_csv(RUL_PATH,   sep=r"\s+", header=None, names=["RUL"])
    return train_df, test_df, rul_df


# =========================
# Préparation du train
# =========================
def prepare_train(train_df):
    max_cycle = train_df.groupby("unit_number")["time_cycles"].max().reset_index()
    max_cycle.columns = ["unit_number", "max_cycles"]
    train_df = train_df.merge(max_cycle, on="unit_number", how="left")
    train_df["RUL"] = train_df["max_cycles"] - train_df["time_cycles"]
    train_df.drop(columns=["max_cycles"], inplace=True)
    return train_df


# =========================
# Suppression colonnes constantes
# =========================
def drop_constant_columns(train_df, test_df):
    const_cols = train_df.columns[train_df.nunique() == 1]
    train_df = train_df.drop(columns=const_cols)
    test_df  = test_df.drop(columns=const_cols)
    return train_df, test_df


# =========================
# Normalisation
# =========================
def scale_features(train_df, test_df):
    scaler = MinMaxScaler()
    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    test_df[feature_cols]  = scaler.transform(test_df[feature_cols])
    return train_df, test_df



# =========================
# Séquences LSTM
# =========================
def create_sequences(df, seq_length):
    X, y = [], []
    for unit in df["unit_number"].unique():
        unit_df = df[df["unit_number"] == unit].sort_values("time_cycles")
        data = unit_df[feature_cols].values
        labels = unit_df["RUL"].values

        for start in range(len(unit_df) - seq_length + 1):
            X.append(data[start:start + seq_length])
            y.append(labels[start + seq_length - 1])
    return np.array(X), np.array(y)


def create_test_sequences(test_df):
    X = []
    for unit in test_df["unit_number"].unique():
        unit_df = test_df[test_df["unit_number"] == unit].sort_values("time_cycles")
        if len(unit_df) >= SEQ_LENGTH:
            X.append(unit_df[feature_cols].values[-SEQ_LENGTH:])
    return np.array(X)


# =========================
# Modèles
# =========================
def build_lstm(input_shape):
    model = Sequential([
        LSTM(100, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(50),
        Dropout(0.2),
        Dense(1, activation="linear")
    ])
    model.compile(optimizer="adam", loss="mse")
    return model

def build_cnn_lstm(input_shape):
    model = Sequential([
        Conv1D(64, kernel_size=3, activation="relu", input_shape=input_shape),
        MaxPooling1D(pool_size=2),
        LSTM(100, return_sequences=True),
        Dropout(0.2),
        LSTM(50),
        Dropout(0.2),
        Dense(1, activation="linear")
    ])
    model.compile(optimizer="adam", loss="mse")
    return model

# =========================
# Évaluation
# =========================
def evaluate_model(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"\n{name}")
    print(f"MAE  : {mae:.2f} cycles")
    print(f"RMSE : {rmse:.2f} cycles")
    return mae, rmse

# =========================
# MAIN
# =========================
def main():
    print("Chargement des données...")
    train_df, test_df, rul_df = load_data()

    print("Préparation du train...")
    train_df = prepare_train(train_df)

    print("Suppression des colonnes constantes...")
    train_df, test_df = drop_constant_columns(train_df, test_df)

    print("Normalisation...")
    train_df, test_df = scale_features(train_df, test_df)

    print("Création des séquences...")
    X_train, y_train = create_sequences(train_df, SEQ_LENGTH)
    X_test = create_test_sequences(test_df)
    y_test = rul_df["RUL"].values

    # ========= Random Forest =========
    print("\n--- Random Forest ---")
    X_train_rf = X_train.reshape(X_train.shape[0], -1)
    X_test_rf  = X_test.reshape(X_test.shape[0], -1)

    rf = RandomForestRegressor(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    rf.fit(X_train_rf, y_train)
    y_pred_rf = rf.predict(X_test_rf)
    evaluate_model("Random Forest", y_test, y_pred_rf)

    # ========= LSTM =========
    print("\n--- LSTM ---")
    lstm = build_lstm((SEQ_LENGTH, len(feature_cols)))
    es = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

    lstm.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=50,
        batch_size=64,
        callbacks=[es],
        verbose=2
    )

    y_pred_lstm = lstm.predict(X_test).reshape(-1)
    evaluate_model("LSTM", y_test, y_pred_lstm)

    # ========= CNN-LSTM =========
    print("\n--- CNN-LSTM ---")
    cnn_lstm = build_cnn_lstm((SEQ_LENGTH, len(feature_cols)))

    cnn_lstm.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=50,
        batch_size=64,
        callbacks=[es],
        verbose=2
    )

    y_pred_cnn = cnn_lstm.predict(X_test).reshape(-1)
    evaluate_model("CNN-LSTM", y_test, y_pred_cnn)

    print("\n Pipeline terminé avec succès.")

# =========================

if __name__ == "__main__":
    main()