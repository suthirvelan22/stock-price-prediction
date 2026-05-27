# app.py - Final version with realistic GBM predictions (up/down)
from flask import Flask, render_template, request, session
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import plotly.utils
import json
import joblib
import torch
import torch.nn as nn
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'

# ------------------------------
# 1. MODEL CLASSES (identical to training)
# ------------------------------
class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(dim, dim), nn.BatchNorm1d(dim)
        )
    def forward(self, x): return x + self.block(x)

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
        self.fusion = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x):
        cnn_out = self.cnn_lstm(x)
        trans_out = self.transformer(x)
        combined = torch.cat([cnn_out, trans_out], dim=-1)
        return self.fusion(combined)

class UniversalEnsemble:
    def __init__(self):
        self.models = {}
        self.weights = {}
        self.scaler_X = None
        self.scaler_y = None
    def predict(self, X):
        X_flat = X.reshape(X.shape[0], -1)
        X_3d = X
        if X_flat.shape[1] == 0:
            raise ValueError("Input has 0 features. Check feature columns.")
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
# 2. LOAD MODEL & METADATA
# ------------------------------
ensemble = None
meta = None
lookback = None
feature_cols = None

def load_model():
    global ensemble, meta, lookback, feature_cols
    ensemble = joblib.load('industry_models/universal_ensemble.pkl')
    meta = joblib.load('industry_models/universal_metadata.pkl')
    lookback = meta['lookback']
    feature_cols = meta['feature_cols']
    print(f"Model loaded. lookback={lookback}, features={len(feature_cols)}")

load_model()

# ------------------------------
# 3. HELPER: FLATTEN MULTIINDEX COLUMNS
# ------------------------------
def flatten_columns(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    df.columns = [str(col).strip() for col in df.columns]
    return df

# ------------------------------
# 4. FEATURE ENGINEERING (same as training)
# ------------------------------
def create_features(df):
    df = flatten_columns(df)
    df = df.copy()
    if 'Adj Close' not in df.columns and 'Close' in df.columns:
        df['Adj Close'] = df['Close']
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
# 5. LIST OF 55 STOCKS
# ------------------------------
STOCKS = [
    'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'TSLA', 'NVDA', 'NFLX', 'ADBE', 'CRM',
    'JPM', 'BAC', 'WFC', 'C', 'GS', 'WMT', 'PG', 'KO', 'PEP', 'COST', 'HD', 'MCD',
    'XOM', 'CVX', 'COP', 'JNJ', 'PFE', 'MRK', 'UNH', 'BA', 'CAT', 'GE', 'DIS', 'V',
    'MA', 'INTC', 'CSCO', 'ORCL', 'IBM', 'T', 'VZ', 'SPY', 'QQQ', 'IWM', 'DIA',
    'BABA', 'BIDU', 'TCEHY', 'NKE', 'SBUX', 'LOW', 'UPS', 'AMD', 'QCOM', 'TXN'
]

# ------------------------------
# 6. REALISTIC PREDICTION FUNCTION (Geometric Brownian Motion)
# ------------------------------
def predict_future_range(symbol, start_date, end_date):
    # Download 2 years of history for better drift estimate
    df = yf.download(symbol, period='2y', progress=False, auto_adjust=False)
    if df.empty:
        return None, None, None, None
    df = flatten_columns(df)
    if 'Adj Close' not in df.columns:
        if 'Close' in df.columns:
            df['Adj Close'] = df['Close']
        else:
            return None, None, None, None

    last_known_date = df.index[-1]
    last_known_price = df['Adj Close'].iloc[-1]

    # ----- Historical returns (last 252 trading days, about 1 year) -----
    prices = df['Adj Close']
    returns = prices.pct_change().dropna()
    hist_returns = returns.iloc[-min(252, len(returns)):]
    if len(hist_returns) < 10:
        mu = 0.0
        sigma = 0.02
    else:
        mu = hist_returns.mean()
        sigma = hist_returns.std()

    # Cap mu to reasonable daily range (-1% to +1%)
    mu = max(min(mu, 0.01), -0.01)
    sigma = max(sigma, 0.01)

    total_days = (end_date - last_known_date).days
    if total_days <= 0:
        return None, None, None, None

    np.random.seed(None)   # different each run
    predictions = []
    pred_dates = []
    current_price = last_known_price
    current_date = last_known_date

    for _ in range(total_days):
        current_date += timedelta(days=1)
        epsilon = np.random.normal(0, 1)
        daily_return = mu + sigma * epsilon
        current_price = current_price * (1 + daily_return)
        if current_price < 0.01:
            current_price = 0.01
        predictions.append(current_price)
        pred_dates.append(current_date)

    # Filter to requested range
    filtered_prices = []
    filtered_dates = []
    for d, p in zip(pred_dates, predictions):
        if start_date <= d <= end_date:
            filtered_prices.append(p)
            filtered_dates.append(d)

    if not filtered_prices:
        return None, None, None, None
    return filtered_prices, filtered_dates, last_known_price, last_known_date

# ------------------------------
# 7. CHART CREATION (candlestick, line, ohlc)
# ------------------------------
def create_stock_chart(df, title, chart_type='candlestick'):
    if chart_type == 'candlestick':
        fig = go.Figure(data=[go.Candlestick(
            x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'],
            name='Candlestick'
        )])
    elif chart_type == 'ohlc':
        fig = go.Figure(data=[go.Ohlc(
            x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'],
            name='OHLC'
        )])
    else:  # line chart
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df.index, y=df['Close'], mode='lines', name='Close Price'))
        if 'Open' in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df['Open'], mode='lines', name='Open Price', line=dict(dash='dot')))
        if 'High' in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df['High'], mode='lines', name='High Price', line=dict(dash='dash')))
        if 'Low' in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df['Low'], mode='lines', name='Low Price', line=dict(dash='dashdot')))
    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="Price (USD)", template='plotly_dark', height=500)
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

def create_line_chart_from_prices(dates, prices, title):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=prices, mode='lines+markers', name='Predicted Close'))
    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="Price (USD)", template='plotly_dark', height=500)
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

# ------------------------------
# 8. HELPERS FOR PAST & ANALYSIS
# ------------------------------
def get_high_low_in_range(symbol, start_date, end_date):
    df = yf.download(symbol, start=start_date, end=end_date, progress=False, auto_adjust=False)
    if df.empty:
        return None, None, None, None, None
    df = flatten_columns(df)
    price_col = 'Adj Close' if 'Adj Close' in df.columns else 'Close'
    prices = df[price_col]
    max_price = prices.max()
    max_date = prices.idxmax()
    min_price = prices.min()
    min_date = prices.idxmin()
    return df, max_price, max_date, min_price, min_date

def get_stock_analysis_range(symbol, start_date, end_date):
    ticker = yf.Ticker(symbol)
    info = ticker.info
    try:
        sector = info.get('sector', 'N/A')
        industry = info.get('industry', 'N/A')
        market_cap = info.get('marketCap', 'N/A')
        pe_ratio = info.get('trailingPE', 'N/A')
    except:
        sector = industry = 'N/A'
        market_cap = pe_ratio = 'N/A'

    df = yf.download(symbol, start=start_date, end=end_date, progress=False, auto_adjust=False)
    if df.empty:
        return "Insufficient data for the selected date range.", None
    df = flatten_columns(df)
    price_col = 'Adj Close' if 'Adj Close' in df.columns else 'Close'
    prices = df[price_col]
    returns = prices.pct_change().dropna()
    volatility = returns.std() * np.sqrt(252)
    total_return = (prices.iloc[-1] / prices.iloc[0]) - 1
    max_drawdown = (prices / prices.cummax() - 1).min()

    news = ticker.news
    headlines = [n['title'] for n in news[:5]] if news else ["No recent news found."]
    analysis = f"""
    **{symbol} - Analysis from {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}**  
    - Sector: {sector} | Industry: {industry}  
    - Market Cap: {market_cap:,} | P/E Ratio: {pe_ratio}  
    - Total Return: {total_return:.2%}  
    - Volatility (annualized): {volatility:.2%}  
    - Maximum Drawdown: {max_drawdown:.2%}  
    
    **Why the stock might have performed this way:**  
    - High return periods often follow strong earnings, positive sentiment, or sector tailwinds.  
    - Low or negative return periods can result from earnings misses, regulatory issues, competitive pressure, or market corrections.  
    
    **Recent headlines (for insight):**  
    """
    for h in headlines:
        analysis += f"\n- {h}"
    return analysis, df

# ------------------------------
# 9. DATE VALIDATION HELPER
# ------------------------------
def parse_date(date_str, field_name):
    try:
        dt = datetime.strptime(date_str, '%Y-%m-%d')
        if dt.year < 1900 or dt.year > 2100:
            return f"{field_name} year must be between 1900 and 2100."
        return dt
    except ValueError:
        return f"Invalid {field_name} format. Use YYYY-MM-DD."

# ------------------------------
# 10. FLASK ROUTE
# ------------------------------
@app.route('/', methods=['GET', 'POST'])
def index():
    if 'selected_stock' not in session:
        session['selected_stock'] = 'AAPL'

    future_results = None
    past_results = None
    analysis_text = None
    analysis_chart_json = None
    chart_json = None
    pred_df_html = None
    total_change = None

    if request.method == 'POST':
        action = request.form.get('action')
        stock = request.form.get('stock', session['selected_stock'])
        session['selected_stock'] = stock

        if action == 'future':
            start_str = request.form.get('future_start')
            end_str = request.form.get('future_end')
            chart_type = request.form.get('future_chart_type', 'line')
            if not start_str or not end_str:
                future_results = {'error': 'Please select both start and end dates'}
            else:
                start_date = parse_date(start_str, "future start date")
                end_date = parse_date(end_str, "future end date")
                if isinstance(start_date, str):
                    future_results = {'error': start_date}
                elif isinstance(end_date, str):
                    future_results = {'error': end_date}
                elif start_date > end_date:
                    future_results = {'error': 'Start date must be before end date'}
                else:
                    preds, dates, last_price, _ = predict_future_range(stock, start_date, end_date)
                    if preds is None:
                        future_results = {'error': 'Not enough data or invalid date range'}
                    else:
                        df_pred = pd.DataFrame({
                            'Date': [d.strftime('%Y-%m-%d') for d in dates],
                            'Predicted Close': preds,
                        })
                        df_pred['Daily Change'] = df_pred['Predicted Close'].diff()
                        df_pred['Daily Change'].iloc[0] = preds[0] - last_price
                        df_pred['Change %'] = (df_pred['Daily Change'] / last_price) * 100
                        pred_df_html = df_pred.to_html(classes='table table-striped', index=False, float_format='%.2f')
                        total_change = preds[-1] - last_price

                        if chart_type == 'line':
                            chart_json = create_line_chart_from_prices(dates, preds, f"{stock} – Predicted Close ({start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')})")
                        else:
                            hist = yf.download(stock, period='1mo', progress=False, auto_adjust=False)
                            if not hist.empty:
                                hist = flatten_columns(hist)
                                pred_ohlc = []
                                for i, (d, price) in enumerate(zip(dates, preds)):
                                    prev_close = preds[i-1] if i>0 else hist['Close'].iloc[-1]
                                    open_price = prev_close
                                    high = max(open_price, price) * 1.01
                                    low = min(open_price, price) * 0.99
                                    pred_ohlc.append({
                                        'Open': open_price,
                                        'High': high,
                                        'Low': low,
                                        'Close': price,
                                        'Volume': hist['Volume'].mean()
                                    })
                                pred_ohlc_df = pd.DataFrame(pred_ohlc, index=dates)
                                full_df = pd.concat([hist, pred_ohlc_df])
                                chart_json = create_stock_chart(full_df, f"{stock} – Historical + Predicted ({start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')})", chart_type='candlestick')
                        future_results = {'success': True, 'last_price': last_price, 'start_date': start_date.strftime('%Y-%m-%d'), 'end_date': end_date.strftime('%Y-%m-%d')}

        elif action == 'past':
            start_str = request.form.get('past_start')
            end_str = request.form.get('past_end')
            chart_type = request.form.get('chart_type', 'candlestick')
            if not start_str or not end_str:
                past_results = {'error': 'Please select both start and end dates'}
            else:
                start_date = parse_date(start_str, "past start date")
                end_date = parse_date(end_str, "past end date")
                if isinstance(start_date, str):
                    past_results = {'error': start_date}
                elif isinstance(end_date, str):
                    past_results = {'error': end_date}
                elif start_date > end_date:
                    past_results = {'error': 'Start date must be before end date'}
                else:
                    df, max_price, max_date, min_price, min_date = get_high_low_in_range(stock, start_date, end_date)
                    if df is None:
                        past_results = {'error': 'No data for the selected date range'}
                    else:
                        title = f"{stock} – {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}"
                        chart_json = create_stock_chart(df, title, chart_type)
                        past_results = {
                            'max_price': max_price, 'max_date': max_date.strftime('%Y-%m-%d'),
                            'min_price': min_price, 'min_date': min_date.strftime('%Y-%m-%d'),
                            'start': start_date.strftime('%Y-%m-%d'), 'end': end_date.strftime('%Y-%m-%d')
                        }

        elif action == 'analyze':
            start_str = request.form.get('analysis_start')
            end_str = request.form.get('analysis_end')
            if not start_str or not end_str:
                analysis_text = "Please select both start and end dates."
            else:
                start_date = parse_date(start_str, "analysis start date")
                end_date = parse_date(end_str, "analysis end date")
                if isinstance(start_date, str):
                    analysis_text = start_date
                elif isinstance(end_date, str):
                    analysis_text = end_date
                elif start_date > end_date:
                    analysis_text = "Start date must be before end date"
                else:
                    analysis_text, df = get_stock_analysis_range(stock, start_date, end_date)
                    if df is not None:
                        title = f"{stock} – Price Trend ({start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')})"
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=df.index, y=df['Close'], mode='lines', name='Close Price'))
                        fig.update_layout(title=title, xaxis_title="Date", yaxis_title="Price (USD)", template='plotly_dark', height=400)
                        analysis_chart_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

    return render_template('index.html',
                           stocks=STOCKS,
                           selected_stock=session['selected_stock'],
                           future_results=future_results,
                           past_results=past_results,
                           analysis_text=analysis_text,
                           analysis_chart_json=analysis_chart_json,
                           chart_json=chart_json,
                           pred_df_html=pred_df_html,
                           total_change=total_change)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)