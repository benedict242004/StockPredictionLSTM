import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import time

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, BatchNormalization

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(page_title="Stock Price Prediction", layout="wide")

st.title("Stock Price Prediction Using LSTM")
st.markdown("Forecasting based on historical price, volume, technical indicators, and market indicators.")

np.random.seed(42)
tf.random.set_seed(42)

SEQ_LEN = 60
FORECAST_HORIZON = 5
TRAIN_RATIO = 0.8

# --------------------------------------------------
# STOCK OPTIONS
# --------------------------------------------------
stock_options = {
    "Apple (AAPL)": "AAPL",
    "Tesla (TSLA)": "TSLA",
    "Amazon (AMZN)": "AMZN",
    "Google (GOOGL)": "GOOGL",
    "Microsoft (MSFT)": "MSFT",
    "Infosys (INFY)": "INFY",
    "Reliance (RELIANCE.NS)": "RELIANCE.NS"
}

selected_stock = st.selectbox("Select Stock", list(stock_options.keys()))
ticker = stock_options[selected_stock]

market_map = {
    "AAPL": "^GSPC",
    "TSLA": "^GSPC",
    "AMZN": "^GSPC",
    "GOOGL": "^GSPC",
    "MSFT": "^GSPC",
    "INFY": "^NSEI",
    "RELIANCE.NS": "^NSEI"
}
market_index_symbol = market_map.get(ticker, "^GSPC")

# --------------------------------------------------
# DATA LOADING (FIXED)
# --------------------------------------------------
@st.cache_data
def load_data(stock_symbol, market_symbol, start="2018-01-01"):
    for _ in range(3):
        try:
            stock = yf.download(stock_symbol, start=start, progress=False)
            market = yf.download(market_symbol, start=start, progress=False)
            vix = yf.download("^VIX", start=start, progress=False)

            if stock is not None and not stock.empty:
                df = stock.copy()

                df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
                market.columns = [c[0] if isinstance(c, tuple) else c for c in market.columns]
                vix.columns = [c[0] if isinstance(c, tuple) else c for c in vix.columns]

                df["Market_Close"] = market.get("Close", np.nan)
                df["VIX"] = vix.get("Close", np.nan)

                df = df.sort_index()
                df = df.ffill().bfill()

                return df

        except:
            time.sleep(1)

    return pd.DataFrame()

# --------------------------------------------------
# FEATURE ENGINEERING (FIXED)
# --------------------------------------------------
def engineer_features(df):
    d = df.copy()

    d["SMA_20"] = d["Close"].rolling(20).mean()
    d["SMA_50"] = d["Close"].rolling(50).mean()
    d["EMA_12"] = d["Close"].ewm(span=12).mean()
    d["EMA_26"] = d["Close"].ewm(span=26).mean()
    d["MACD"] = d["EMA_12"] - d["EMA_26"]

    delta = d["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-10)
    d["RSI_14"] = 100 - (100 / (1 + rs))

    d["Log_Return"] = np.log(d["Close"] / d["Close"].shift(1))
    d["Volatility"] = d["Log_Return"].rolling(20).std()

    d["Market_Return"] = np.log(d["Market_Close"] / d["Market_Close"].shift(1))
    d["Relative_Strength"] = d["Log_Return"] - d["Market_Return"]

    d = d.replace([np.inf, -np.inf], np.nan)
    d = d.dropna()

    return d

# --------------------------------------------------
# MAIN
# --------------------------------------------------
with st.spinner("Loading market data..."):
    raw_df = load_data(ticker, market_index_symbol)

if raw_df.empty:
    st.error("No data found for the selected stock.")
    st.stop()

df = engineer_features(raw_df)

FEATURE_COLS = [
    "Open","High","Low","Close","Volume",
    "SMA_20","SMA_50","EMA_12","MACD","RSI_14",
    "Log_Return","Volatility",
    "Market_Close","VIX","Market_Return","Relative_Strength"
]

feature_data = df[FEATURE_COLS].values
target_data = df["Close"].values.reshape(-1,1)

# --------------------------------------------------
# SPLIT
# --------------------------------------------------
N = len(df)
train_end = int(N * TRAIN_RATIO)

train_features = feature_data[:train_end]
test_features = feature_data[train_end - SEQ_LEN:]

train_target = target_data[:train_end]
test_target = target_data[train_end - SEQ_LEN:]

# --------------------------------------------------
# SCALING
# --------------------------------------------------
feature_scaler = MinMaxScaler()
target_scaler = MinMaxScaler()

feature_scaler.fit(train_features)
target_scaler.fit(train_target)

scaled_train_features = feature_scaler.transform(train_features)
scaled_test_features = feature_scaler.transform(test_features)

scaled_train_target = target_scaler.transform(train_target).flatten()
scaled_test_target = target_scaler.transform(test_target).flatten()

# --------------------------------------------------
# SEQUENCES
# --------------------------------------------------
def create_sequences(X, y, seq_len, horizon):
    Xs, ys = [], []
    for i in range(seq_len, len(X) - horizon + 1):
        Xs.append(X[i-seq_len:i])
        ys.append(y[i:i+horizon])
    return np.array(Xs), np.array(ys)

X_train, y_train = create_sequences(scaled_train_features, scaled_train_target, SEQ_LEN, FORECAST_HORIZON)
X_test, y_test = create_sequences(scaled_test_features, scaled_test_target, SEQ_LEN, FORECAST_HORIZON)

# --------------------------------------------------
# MODEL
# --------------------------------------------------
def build_model():
    inputs = Input(shape=(SEQ_LEN, X_train.shape[2]))

    x = LSTM(64, return_sequences=True)(inputs)
    x = Dropout(0.2)(x)

    x = LSTM(32)(x)
    x = Dropout(0.2)(x)

    x = Dense(32, activation="relu")(x)
    x = BatchNormalization()(x)

    outputs = Dense(FORECAST_HORIZON)(x)

    model = Model(inputs, outputs)
    model.compile(optimizer="adam", loss="mse")

    return model

model = build_model()
model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=0)

# --------------------------------------------------
# PREDICTIONS
# --------------------------------------------------
preds = model.predict(X_test)

pred_step1 = target_scaler.inverse_transform(preds[:, 0].reshape(-1, 1)).flatten()
true_step1 = target_scaler.inverse_transform(y_test[:, 0].reshape(-1, 1)).flatten()

rmse = np.sqrt(mean_squared_error(true_step1, pred_step1))
mae = mean_absolute_error(true_step1, pred_step1)
r2 = r2_score(true_step1, pred_step1)

direction_true = np.sign(np.diff(true_step1))
direction_pred = np.sign(np.diff(pred_step1))
direction_acc = (direction_true == direction_pred).mean() * 100

# Future prediction
last_seq = feature_scaler.transform(feature_data)[-SEQ_LEN:]
last_seq = last_seq.reshape(1, SEQ_LEN, len(FEATURE_COLS))

future_pred = model.predict(last_seq)
future_prices = target_scaler.inverse_transform(future_pred.reshape(-1,1)).flatten()

# --------------------------------------------------
# UI
# --------------------------------------------------
st.subheader("Model Summary")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Latest Predicted Price", f"${pred_step1[-1]:.2f}")
col2.metric("Latest Actual Price", f"${true_step1[-1]:.2f}")
col3.metric("RMSE", f"{rmse:.2f}")
col4.metric("Directional Accuracy", f"{direction_acc:.1f}%")

col5, col6 = st.columns(2)
col5.metric("MAE", f"{mae:.2f}")
col6.metric("R² Score", f"{r2:.3f}")

st.subheader("Actual vs Predicted Price")

fig, ax = plt.subplots(figsize=(12,5))
ax.plot(true_step1, label="Actual Price")
ax.plot(pred_step1, label="Predicted Price")
ax.legend()
ax.grid(alpha=0.3)
st.pyplot(fig)

st.subheader("Next 5-Day Forecast")

forecast_df = pd.DataFrame({
    "Day": [f"Day {i+1}" for i in range(FORECAST_HORIZON)],
    "Predicted Price": [round(float(x),2) for x in future_prices]
})

st.dataframe(forecast_df, use_container_width=True)

# --------------------------------------------------
# EXTRA UI (DATASET + FEATURES)
# --------------------------------------------------
with st.expander("Features used by the model"):
    st.write(FEATURE_COLS)

with st.expander("Preview of engineered dataset"):
    st.dataframe(df.tail(10), use_container_width=True)