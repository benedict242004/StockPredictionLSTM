import numpy as np
import pandas as pd
import yfinance as yf
import joblib

from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, BatchNormalization, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping

# -------------------------------
# CONFIG
# -------------------------------
TICKER = "AAPL"
MARKET = "^GSPC"
SEQ_LEN = 90

# -------------------------------
# DATA
# -------------------------------
stock = yf.download(TICKER, start="2015-01-01")
market = yf.download(MARKET, start="2015-01-01")
vix = yf.download("^VIX", start="2015-01-01")

df = stock.copy()
df["Market_Close"] = market["Close"]
df["VIX"] = vix["Close"]
df = df.ffill().dropna()

# -------------------------------
# FEATURES
# -------------------------------
df["SMA_20"] = df["Close"].rolling(20).mean()
df["EMA_12"] = df["Close"].ewm(span=12).mean()

df["Log_Return"] = np.log(df["Close"] / df["Close"].shift(1))
df["Volatility"] = df["Log_Return"].rolling(20).std()

df["Market_Return"] = np.log(df["Market_Close"] / df["Market_Close"].shift(1))

df = df.dropna()

FEATURES = [
    "Open","High","Low","Close","Volume",
    "SMA_20","EMA_12","Log_Return","Volatility",
    "Market_Close","VIX","Market_Return"
]

X_data = df[FEATURES].values
y_data = df["Close"].values.reshape(-1,1)

# -------------------------------
# SCALING
# -------------------------------
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_scaled = scaler_X.fit_transform(X_data)
y_scaled = scaler_y.fit_transform(y_data)

# -------------------------------
# SEQUENCES
# -------------------------------
def create_sequences(X, y, seq_len):
    Xs, ys = [], []
    for i in range(seq_len, len(X)):
        Xs.append(X[i-seq_len:i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)

X, y = create_sequences(X_scaled, y_scaled, SEQ_LEN)

split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# -------------------------------
# MODEL
# -------------------------------
inputs = Input(shape=(SEQ_LEN, X.shape[2]))

x = Bidirectional(LSTM(64, return_sequences=True))(inputs)
x = Dropout(0.2)(x)

x = Bidirectional(LSTM(32))(x)
x = Dropout(0.2)(x)

x = Dense(32, activation="relu")(x)
x = BatchNormalization()(x)

output = Dense(1)(x)

model = Model(inputs, output)
model.compile(optimizer="adam", loss="mse")

# -------------------------------
# TRAIN
# -------------------------------
model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.1,
    callbacks=[EarlyStopping(patience=10, restore_best_weights=True)]
)

# -------------------------------
# SAVE
# -------------------------------
model.save("model.keras")
joblib.dump(scaler_X, "scaler_X.pkl")
joblib.dump(scaler_y, "scaler_y.pkl")

print("Model trained and saved successfully!")