# train.py - Universal stock prediction pipeline with 20 epochs (fast)
import yfinance as yf
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
import joblib
import warnings
from datetime import datetime
import os
import tempfile
from scipy.optimize import minimize

warnings.filterwarnings('ignore')

# ------------------------------
# 1. FEATURE ENGINEERING
# ------------------------------
def create_features(df):
    """Create a clean feature set. Input df must have 'Adj Close' as Series."""
    df = df.copy()
    if isinstance(df['Adj Close'], pd.DataFrame):
        price = df['Adj Close'].iloc[:, 0]
    else:
        price = df['Adj Close']

    df['returns'] = price.pct_change()
    df['log_returns'] = np.log1p(df['returns'])
    df['high_low_ratio'] = (df['High'] - df['Low']) / df['Close']

    df['volume_ratio'] = df['Volume'] / df['Volume'].rolling(20).mean()

    for window in [5, 10, 20, 50, 100]:
        sma = price.rolling(window).mean()
        df[f'sma_{window}'] = sma
        df[f'price_to_sma_{window}'] = price / sma

    df['volatility'] = df['returns'].rolling(20).std()

    delta = price.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    df['rsi'] = 100 - (100 / (1 + rs))

    ema12 = price.ewm(span=12, adjust=False).mean()
    ema26 = price.ewm(span=26, adjust=False).mean()
    df['macd'] = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_diff'] = df['macd'] - df['macd_signal']

    sma20 = price.rolling(20).mean()
    std20 = price.rolling(20).std()
    df['bb_upper'] = sma20 + 2 * std20
    df['bb_lower'] = sma20 - 2 * std20
    df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / sma20
    df['bb_position'] = (price - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])

    df = df.dropna()
    return df

# ------------------------------
# 2. SEQUENCE CREATION
# ------------------------------
def create_sequences(data, labels, lookback=60, horizon=1):
    X, y = [], []
    for i in range(lookback, len(data) - horizon + 1):
        X.append(data[i - lookback:i])
        y.append(labels[i + horizon - 1])
    return np.array(X), np.array(y)

# ------------------------------
# 3. DEEP LEARNING MODELS
# ------------------------------
class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(dim, dim), nn.BatchNorm1d(dim)
        )
    def forward(self, x):
        return x + self.block(x)

class CNNLSTM(nn.Module):
    def __init__(self, input_dim=10, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        self.pool = nn.MaxPool1d(2)
        self.lstm = nn.LSTM(128, hidden_dim, 2, batch_first=True, dropout=dropout, bidirectional=True)
        self.attention = nn.MultiheadAttention(hidden_dim * 2, num_heads=4, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64), nn.ReLU(), nn.Dropout(dropout),
            ResidualBlock(64), nn.Linear(64, 1)
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = x.permute(0, 2, 1)
        lstm_out, _ = self.lstm(x)
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        return self.fc(attn_out[:, -1, :])

class TransformerModel(nn.Module):
    def __init__(self, input_dim=10, d_model=128, nhead=8, num_layers=3, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = nn.Parameter(torch.randn(1, 100, d_model))
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.fc = nn.Sequential(nn.Linear(d_model, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x):
        x = self.input_proj(x) + self.pos_encoder[:, :x.shape[1], :]
        x = self.transformer(x)
        return self.fc(x[:, -1, :])

class DeepStockPredictor(nn.Module):
    def __init__(self, input_dim=10, hidden_dim=128):
        super().__init__()
        self.cnn_lstm = CNNLSTM(input_dim, hidden_dim)
        self.transformer = TransformerModel(input_dim)
        self.fusion = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(),
            nn.Linear(32, 1)          # linear output (unbounded)
        )

    def forward(self, x):
        cnn_out = self.cnn_lstm(x)
        trans_out = self.transformer(x)
        combined = torch.cat([cnn_out, trans_out], dim=-1)
        return self.fusion(combined)

# ------------------------------
# 4. UNIVERSAL ENSEMBLE (epochs changed to 20)
# ------------------------------
class UniversalEnsemble:
    def __init__(self):
        self.models = {}
        self.weights = {}
        self.scaler_X = RobustScaler()
        self.scaler_y = RobustScaler()

    def _train_pytorch(self, model_class, X_3d, y_scaled, epochs=20):   # <-- CHANGED TO 20
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        X_t = torch.tensor(X_3d, dtype=torch.float32)
        y_t = torch.tensor(y_scaled, dtype=torch.float32).view(-1, 1)

        split = int(0.8 * len(X_t))
        train_ds = TensorDataset(X_t[:split], y_t[:split])
        val_ds = TensorDataset(X_t[split:], y_t[split:])
        train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

        model = model_class(input_dim=X_3d.shape[-1]).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
        criterion = nn.HuberLoss()

        best_loss = float('inf')
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pth') as tmp:
            tmp_path = tmp.name

        for epoch in range(epochs):
            model.train()
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                loss = criterion(model(bx), by)
                loss.backward()
                optimizer.step()

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for bx, by in val_loader:
                    bx, by = bx.to(device), by.to(device)
                    val_loss += criterion(model(bx), by).item()
            val_loss /= len(val_loader)
            scheduler.step(val_loss)

            if val_loss < best_loss:
                best_loss = val_loss
                torch.save(model.state_dict(), tmp_path)
            # Optional: print progress every 5 epochs
            if (epoch + 1) % 5 == 0:
                print(f"    Epoch {epoch+1}/{epochs} - Val Loss: {val_loss:.6f}")

        model.load_state_dict(torch.load(tmp_path))
        os.unlink(tmp_path)
        return model

    def fit(self, X, y, use_deep=False, val_frac=0.2):   # <-- CHANGED default to False for speed
        X_flat = X.reshape(X.shape[0], -1)
        X_3d = X
        X_scaled = self.scaler_X.fit_transform(X_flat)
        y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

        # Split for weight optimization
        n = len(X_scaled)
        n_val = int(n * val_frac)
        indices = np.random.permutation(n)
        train_idx, val_idx = indices[n_val:], indices[:n_val]

        X_scaled_train = X_scaled[train_idx]
        X_3d_train = X_3d[train_idx]
        y_scaled_train = y_scaled[train_idx]
        X_scaled_val = X_scaled[val_idx]
        X_3d_val = X_3d[val_idx]
        y_scaled_val = y_scaled[val_idx]

        print("🚀 Training XGBoost...")
        self.models['xgb'] = xgb.XGBRegressor(
            n_estimators=500, max_depth=8, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, n_jobs=-1
        )
        self.models['xgb'].fit(X_scaled_train, y_scaled_train)

        print("🌲 Training Random Forest...")
        self.models['rf'] = RandomForestRegressor(
            n_estimators=200, max_depth=15, min_samples_split=5, n_jobs=-1
        )
        self.models['rf'].fit(X_scaled_train, y_scaled_train)

        if use_deep:
            print("🧠 Training CNN-LSTM (20 epochs)...")
            self.models['cnn_lstm'] = self._train_pytorch(CNNLSTM, X_3d_train, y_scaled_train, epochs=20)
            print("📊 Training Transformer (20 epochs)...")
            self.models['transformer'] = self._train_pytorch(TransformerModel, X_3d_train, y_scaled_train, epochs=20)
            print("🎯 Training Deep Ensemble (20 epochs)...")
            self.models['deep'] = self._train_pytorch(DeepStockPredictor, X_3d_train, y_scaled_train, epochs=20)

        self._optimize_weights(X_scaled_val, X_3d_val, y_scaled_val)
        return self

    def _optimize_weights(self, X_scaled, X_3d, y_scaled):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        preds = {}
        for name, model in self.models.items():
            if name in ['xgb', 'rf']:
                preds[name] = model.predict(X_scaled)
            else:
                Xt = torch.tensor(X_3d, dtype=torch.float32).to(device)
                model.to(device)
                model.eval()
                with torch.no_grad():
                    preds[name] = model(Xt).cpu().numpy().ravel()

        def objective(w):
            w = np.array(w)
            combined = sum(w[i] * preds[name] for i, name in enumerate(self.models.keys()))
            return np.mean((y_scaled - combined) ** 2)

        init = np.ones(len(self.models)) / len(self.models)
        bounds = [(0, 1)] * len(self.models)
        cons = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
        res = minimize(objective, init, bounds=bounds, constraints=cons, method='SLSQP')
        self.weights = dict(zip(self.models.keys(), res.x))
        print("✅ Optimized weights:", {k: round(v, 3) for k, v in self.weights.items()})

    def predict(self, X):
        X_flat = X.reshape(X.shape[0], -1)
        X_3d = X
        X_scaled = self.scaler_X.transform(X_flat)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        preds = {}
        for name, model in self.models.items():
            if name in ['xgb', 'rf']:
                preds[name] = model.predict(X_scaled)
            else:
                Xt = torch.tensor(X_3d, dtype=torch.float32).to(device)
                model.to(device)
                model.eval()
                with torch.no_grad():
                    preds[name] = model(Xt).cpu().numpy().ravel()
        ensemble = sum(self.weights[name] * preds[name] for name in self.models.keys())
        return self.scaler_y.inverse_transform(ensemble.reshape(-1, 1)).ravel()

# ------------------------------
# 5. TRAINING PIPELINE (FIXED CONCATENATION)
# ------------------------------
def train_universal_model(stock_symbols, lookback=60, horizon=1, start_date='2010-01-01', use_deep=False):
    all_X, all_y = [], []
    end_date = datetime.today().strftime('%Y-%m-%d')
    print(f"📥 Collecting data for {len(stock_symbols)} stocks from {start_date} to {end_date}")

    for sym in stock_symbols:
        print(f"  -> {sym}", end=' ')
        try:
            df = yf.download(sym, start=start_date, end=end_date, progress=False, auto_adjust=False)
            if df.empty or len(df) < 500:
                print("⚠️ insufficient data")
                continue
            if 'Adj Close' not in df.columns:
                print("⚠️ no Adj Close column")
                continue
            if isinstance(df['Adj Close'], pd.DataFrame):
                df['Adj Close'] = df['Adj Close'].iloc[:, 0]

            df = create_features(df)
            exclude = ['Open', 'High', 'Low', 'Close', 'Volume', 'Adj Close', 'returns', 'log_returns']
            feature_cols = [c for c in df.columns if c not in exclude]
            X_raw = df[feature_cols].values
            y_raw = df['Adj Close'].values
            X_seq, y_seq = create_sequences(X_raw, y_raw, lookback, horizon)

            y_seq = y_seq.ravel()

            if len(X_seq) > 0:
                all_X.append(X_seq)
                all_y.append(y_seq)
                print(f"✅ {len(X_seq)} sequences")
            else:
                print("⚠️ no sequences")
        except Exception as e:
            print(f"❌ error: {str(e)[:80]}")
            continue

    if not all_X:
        raise ValueError("No valid data collected from any stock")

    X = np.vstack(all_X)
    y = np.concatenate(all_y)
    print(f"📊 Total sequences: {len(X)}")

    idx = np.random.permutation(len(X))
    X, y = X[idx], y[idx]

    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    print(f"📅 Train: {len(X_train)} | Val: {len(X_val)}")

    print("\n🚀 Starting universal ensemble training...")
    ensemble = UniversalEnsemble()
    ensemble.fit(X_train, y_train, use_deep=use_deep)

    y_pred = ensemble.predict(X_val)
    mae = mean_absolute_error(y_val, y_pred)
    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
    r2 = r2_score(y_val, y_pred)
    dir_acc = np.mean((np.diff(y_val) > 0) == (np.diff(y_pred) > 0)) if len(y_val) > 1 else 0

    print("\n" + "=" * 50)
    print("🎯 VALIDATION PERFORMANCE")
    print(f"MAE: ${mae:.2f} | RMSE: ${rmse:.2f} | R²: {r2:.4f} | Directional Acc: {dir_acc:.2%}")
    print("=" * 50)

    os.makedirs('industry_models', exist_ok=True)
    joblib.dump(ensemble, 'industry_models/universal_ensemble.pkl')
    joblib.dump({
        'lookback': lookback,
        'horizon': horizon,
        'feature_cols': feature_cols
    }, 'industry_models/universal_metadata.pkl')
    print("💾 Model saved to industry_models/universal_ensemble.pkl")
    return ensemble

# ------------------------------
# 6. RECURSIVE PREDICTION
# ------------------------------
def predict_any_stock(symbol, days_ahead=5, lookback=60):
    ensemble = joblib.load('industry_models/universal_ensemble.pkl')
    meta = joblib.load('industry_models/universal_metadata.pkl')
    required_lookback = meta['lookback']
    feature_cols = meta['feature_cols']

    df = yf.download(symbol, period='1y', progress=False, auto_adjust=False)
    if df.empty or len(df) < required_lookback + 50:
        raise ValueError(f"Insufficient data for {symbol}")
    if isinstance(df['Adj Close'], pd.DataFrame):
        df['Adj Close'] = df['Adj Close'].iloc[:, 0]

    df_features = create_features(df)
    feature_data = df_features[feature_cols].values

    if len(feature_data) < required_lookback:
        raise ValueError("Not enough data after feature engineering")
    current_seq = feature_data[-required_lookback:].copy()

    predictions = []
    for step in range(days_ahead):
        X_input = current_seq.reshape(1, required_lookback, -1)
        next_price = ensemble.predict(X_input)[0]
        predictions.append(next_price)

        last_day = df_features.iloc[-1:].copy()
        last_price = last_day['Adj Close'].values[0]
        scale_factor = next_price / last_price

        new_row = last_day.copy()
        for col in ['Open', 'High', 'Low', 'Close', 'Adj Close']:
            if col in new_row.columns:
                new_row[col] = new_row[col] * scale_factor
        new_row['Volume'] = last_day['Volume'].values[0]

        df_extended = pd.concat([df_features, new_row], ignore_index=True)
        df_extended = create_features(df_extended)

        latest_features = df_extended[feature_cols].iloc[-1].values
        current_seq = np.roll(current_seq, -1, axis=0)
        current_seq[-1] = latest_features
        df_features = df_extended

    return np.array(predictions)

# ------------------------------
# 7. MAIN
# ------------------------------
if __name__ == "__main__":
    # Use fewer stocks for faster testing on your laptop
    stocks = [
        'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'NVDA', 'NFLX', 'JPM', 'BAC', 'WMT'
    ]
    
    # Train with use_deep=False (only tree models) – finishes in ~30-45 mins
    ensemble = train_universal_model(stocks, lookback=60, horizon=1, start_date='2010-01-01', use_deep=False)
    
    # If you want deep learning (20 epochs), change use_deep=True – will take ~3-4 hours
    # ensemble = train_universal_model(stocks, lookback=60, horizon=1, start_date='2010-01-01', use_deep=True)

    print("\n🔮 Testing recursive 5‑day prediction for NFLX:")
    try:
        preds = predict_any_stock('NFLX', days_ahead=5)
        print(f"Next 5 predicted closing prices: {np.round(preds, 2)}")
    except Exception as e:
        print(f"Prediction error: {e}")