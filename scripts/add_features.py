
# --- 特徵工程模組 ---
import pandas as pd
import numpy as np

def load_price_data(file_path='data/data.csv'):
    """載入價格數據並自動偵測收盤價欄位"""
    df = pd.read_csv(file_path)
    close_col = None
    for col in df.columns:
        if col.lower() == 'close' or '收' in col:
            close_col = col
            break
    if close_col is None:
        raise Exception('找不到收盤價欄位')
    return df, close_col

def add_statistical_features(df, close_col, N=10):
    """添加統計學特徵（避免未來洩漏）"""
    # 基本統計量
    df[f'{close_col}_mean_{N}'] = df[close_col].rolling(window=N).mean().shift(1)
    df[f'{close_col}_std_{N}'] = df[close_col].rolling(window=N).std().shift(1)
    df[f'{close_col}_var_{N}'] = df[close_col].rolling(window=N).var().shift(1)
    df[f'{close_col}_median_{N}'] = df[close_col].rolling(window=N).median().shift(1)
    df[f'{close_col}_max_{N}'] = df[close_col].rolling(window=N).max().shift(1)
    df[f'{close_col}_min_{N}'] = df[close_col].rolling(window=N).min().shift(1)
    df[f'{close_col}_range_{N}'] = (df[f'{close_col}_max_{N}'] - df[f'{close_col}_min_{N}']).shift(1)
    df[f'{close_col}_sum_{N}'] = df[close_col].rolling(window=N).sum().shift(1)

    # 分位數統計
    df[f'{close_col}_q25_{N}'] = df[close_col].rolling(window=N).quantile(0.25).shift(1)
    df[f'{close_col}_q75_{N}'] = df[close_col].rolling(window=N).quantile(0.75).shift(1)
    df[f'{close_col}_iqr_{N}'] = (df[f'{close_col}_q75_{N}'] - df[f'{close_col}_q25_{N}']).shift(1)

    # 形狀統計
    df[f'{close_col}_skew_{N}'] = df[close_col].rolling(window=N).skew().shift(1)
    df[f'{close_col}_kurt_{N}'] = df[close_col].rolling(window=N).kurt().shift(1)

    # 變異係數和標準誤
    df[f'{close_col}_cv_{N}'] = (df[f'{close_col}_std_{N}'] / df[f'{close_col}_mean_{N}']).shift(1)
    df[f'{close_col}_sem_{N}'] = (df[f'{close_col}_std_{N}'] / np.sqrt(N)).shift(1)

    # 回報率統計
    df[f'{close_col}_return_{N}'] = df[close_col].pct_change(periods=N).shift(1)
    df[f'{close_col}_return_mean_{N}'] = df[close_col].pct_change().rolling(window=N).mean().shift(1)
    df[f'{close_col}_return_std_{N}'] = df[close_col].pct_change().rolling(window=N).std().shift(1)

    # 動量指標
    df[f'{close_col}_momentum_{N}'] = (df[close_col] / df[close_col].shift(N) - 1).shift(1)
    df[f'{close_col}_roc_{N}'] = ((df[close_col] - df[close_col].shift(N)) / df[close_col].shift(N)).shift(1)

    # 波動率指標
    df[f'{close_col}_volatility_{N}'] = df[close_col].pct_change().rolling(window=N).std().shift(1)
    df[f'{close_col}_realized_vol_{N}'] = (df[close_col].pct_change() ** 2).rolling(window=N).sum().shift(1)

    # 趨勢指標
    df[f'{close_col}_trend_{N}'] = (df[close_col] - df[close_col].shift(N)).shift(1)
    df[f'{close_col}_trend_ratio_{N}'] = (df[close_col] / df[close_col].shift(N)).shift(1)

    # 極端值指標 - 修復未來洩漏問題
    # 正確的zscore計算：使用過去N天的統計量來標準化過去第N+1天的價格
    df[f'{close_col}_zscore_{N}'] = ((df[close_col].shift(1) - df[f'{close_col}_mean_{N}']) / df[f'{close_col}_std_{N}']).shift(1)
    # 正確的MAD計算：使用過去N天的平均值來計算偏差
    df[f'{close_col}_mad_{N}'] = df[close_col].rolling(window=N).apply(lambda x: np.mean(np.abs(x - df[f'{close_col}_mean_{N}'].shift(1)))).shift(1)

    # 自相關指標
    df[f'{close_col}_autocorr_1_{N}'] = df[close_col].rolling(window=N).apply(lambda x: x.autocorr(lag=1) if len(x) > 1 else np.nan).shift(1)
    df[f'{close_col}_autocorr_2_{N}'] = df[close_col].rolling(window=N).apply(lambda x: x.autocorr(lag=2) if len(x) > 2 else np.nan).shift(1)
    return df

def add_technical_indicators(df, close_col, high_col='High', low_col='Low', volume_col='Volume'):
    """添加技術指標特徵"""
    # RSI (相對強弱指標)
    def calculate_rsi(data, period=14):
        delta = data.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    df['rsi_14'] = calculate_rsi(df[close_col], 14).shift(1)
    df['rsi_7'] = calculate_rsi(df[close_col], 7).shift(1)
    df['rsi_21'] = calculate_rsi(df[close_col], 21).shift(1)

    # MACD (移動平均收斂散度) - 添加shift(1)保持一致性
    ema_12 = df[close_col].ewm(span=12, adjust=False).mean()
    ema_26 = df[close_col].ewm(span=26, adjust=False).mean()
    df['macd'] = (ema_12 - ema_26).shift(1)
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean().shift(1)
    df['macd_hist'] = (df['macd'] - df['macd_signal']).shift(1)

    # Stochastic Oscillator - 添加shift(1)保持一致性
    if high_col in df.columns and low_col in df.columns:
        high_14 = df[high_col].rolling(window=14).max()
        low_14 = df[low_col].rolling(window=14).min()
        df['stoch_k'] = (100 * ((df[close_col] - low_14) / (high_14 - low_14))).shift(1)
        df['stoch_d'] = df['stoch_k'].rolling(window=3).mean().shift(1)

    # Williams %R - 添加shift(1)保持一致性
    if high_col in df.columns and low_col in df.columns:
        df['williams_r'] = (-100 * ((high_14 - df[close_col]) / (high_14 - low_14))).shift(1)

    # Commodity Channel Index (CCI) - 修復MAD計算
    typical_price = (df[high_col] + df[low_col] + df[close_col]) / 3
    sma_tp = typical_price.rolling(window=20).mean()
    # 使用過去20天的平均值來計算MAD，避免未來洩漏
    mad_tp = typical_price.rolling(window=20).apply(lambda x: np.mean(np.abs(x - sma_tp.shift(1))))
    df['cci'] = ((typical_price - sma_tp) / (0.015 * mad_tp)).shift(1)

    # Average True Range (ATR)
    if high_col in df.columns and low_col in df.columns:
        high_low = df[high_col] - df[low_col]
        high_close = np.abs(df[high_col] - df[close_col].shift(1))
        low_close = np.abs(df[low_col] - df[close_col].shift(1))
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['atr_14'] = true_range.rolling(window=14).mean().shift(1)

    # Bollinger Bands Position - 添加shift(1)保持一致性
    df['bb_position'] = ((df[close_col] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])).shift(1)

    # Volume indicators (if volume data exists) - 添加shift(1)避免未來洩漏
    if volume_col in df.columns:
        df['volume_ma_10'] = df[volume_col].rolling(window=10).mean().shift(1)
        df['volume_ratio'] = (df[volume_col] / df['volume_ma_10']).shift(1)
        df['volume_change'] = df[volume_col].pct_change().shift(1)
    return df

def add_price_patterns(df, close_col, high_col='High', low_col='Low', open_col='Open'):
    """添加價格模式特徵"""
    # 蠟燭圖模式
    if all(col in df.columns for col in [open_col, high_col, low_col, close_col]):
        # Doji pattern - 添加shift(1)避免未來洩漏
        body_size = np.abs(df[close_col] - df[open_col])
        total_range = df[high_col] - df[low_col]
        df['doji'] = ((body_size / total_range < 0.1).astype(int)).shift(1)

        # Hammer pattern - 添加shift(1)避免未來洩漏
        lower_shadow = np.minimum(df[open_col], df[close_col]) - df[low_col]
        upper_shadow = df[high_col] - np.maximum(df[open_col], df[close_col])
        df['hammer'] = (((lower_shadow > 2 * body_size) & (upper_shadow < body_size)).astype(int)).shift(1)

        # Engulfing patterns - 添加shift(1)避免未來洩漏
        prev_body = np.abs(df[close_col].shift(1) - df[open_col].shift(1))
        df['bullish_engulfing'] = (((df[close_col] > df[open_col]) &
                                    (df[close_col].shift(1) < df[open_col].shift(1)) &
                                    (df[close_col] > df[open_col].shift(1)) &
                                    (df[open_col] < df[close_col].shift(1))).astype(int)).shift(1)

        df['bearish_engulfing'] = (((df[close_col] < df[open_col]) &
                                    (df[close_col].shift(1) > df[open_col].shift(1)) &
                                    (df[close_col] < df[open_col].shift(1)) &
                                    (df[open_col] > df[close_col].shift(1))).astype(int)).shift(1)

    # 價格位置特徵 - 添加shift(1)避免未來洩漏
    df['price_level'] = ((df[close_col] - df[close_col].rolling(window=50).min()) / \
                        (df[close_col].rolling(window=50).max() - df[close_col].rolling(window=50).min())).shift(1)

    # 支撐阻力水平 - 添加shift(1)避免未來洩漏
    df['resistance_20'] = df[close_col].rolling(window=20).max().shift(1)
    df['support_20'] = df[close_col].rolling(window=20).min().shift(1)
    df['resistance_distance'] = ((df['resistance_20'] - df[close_col]) / df[close_col]).shift(1)
    df['support_distance'] = ((df[close_col] - df['support_20']) / df[close_col]).shift(1)
    return df

def add_market_structure(df, close_col, window=20):
    """添加市場結構特徵"""
    # 趨勢強度 - 添加shift(1)避免未來洩漏
    df['trend_strength'] = (np.abs(df[close_col] - df[close_col].shift(window)) / df[close_col].rolling(window).std()).shift(1)

    # 波段長度
    df['swing_length'] = 0
    swing_start = 0
    current_trend = 0

    for i in range(window, len(df)):
        if current_trend == 0:
            if df[close_col].iloc[i] > df[close_col].iloc[swing_start]:
                current_trend = 1
            elif df[close_col].iloc[i] < df[close_col].iloc[swing_start]:
                current_trend = -1
        elif current_trend == 1 and df[close_col].iloc[i] < df[close_col].iloc[swing_start]:
            df.loc[df.index[i], 'swing_length'] = i - swing_start
            swing_start = i
            current_trend = -1
        elif current_trend == -1 and df[close_col].iloc[i] > df[close_col].iloc[swing_start]:
            df.loc[df.index[i], 'swing_length'] = i - swing_start
            swing_start = i
            current_trend = 1

    # 市場波動性階段 - 添加shift(1)避免未來洩漏
    volatility = df[close_col].pct_change().rolling(window=20).std()
    vol_quantile = volatility.rolling(window=100).quantile(0.8)
    df['high_volatility'] = ((volatility > vol_quantile).astype(int)).shift(1)

    # 趨勢持續性 - 添加shift(1)避免未來洩漏
    df['trend_persistence'] = (df[close_col].rolling(window=window).apply(
        lambda x: np.sum(np.sign(x - x.shift(1)) == np.sign(x.iloc[-1] - x.iloc[-2])) / len(x)
    )).shift(1)
    return df

def add_risk_features(df, close_col, confidence_level=0.05):
    """添加風險指標特徵"""
    returns = df[close_col].pct_change().dropna()

    # Value at Risk (VaR) - 添加shift(1)保持一致性
    df['var_95'] = returns.rolling(window=30).quantile(confidence_level).shift(1)
    df['var_99'] = returns.rolling(window=30).quantile(0.01).shift(1)

    # Conditional VaR (CVaR/Expected Shortfall) - 添加shift(1)保持一致性
    def calculate_cvar(returns, confidence_level):
        var = returns.quantile(confidence_level)
        return returns[returns <= var].mean()

    df['cvar_95'] = returns.rolling(window=30).apply(lambda x: calculate_cvar(x, confidence_level)).shift(1)
    df['cvar_99'] = returns.rolling(window=30).apply(lambda x: calculate_cvar(x, 0.01)).shift(1)

    # Maximum Drawdown - 添加shift(1)保持一致性
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    df['max_drawdown'] = drawdown.rolling(window=30).min().shift(1)

    # Sharpe Ratio (assuming risk-free rate = 0) - 添加shift(1)保持一致性
    excess_returns = returns  # risk-free rate = 0
    df['sharpe_ratio'] = (excess_returns.rolling(window=30).mean() / excess_returns.rolling(window=30).std()).shift(1)

    # Sortino Ratio - 添加shift(1)保持一致性
    downside_returns = returns[returns < 0]
    df['sortino_ratio'] = (excess_returns.rolling(window=30).mean() / downside_returns.rolling(window=30).std()).shift(1)
    return df

def add_temporal_features(df, date_col='Date'):
    """添加時間特徵"""
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
        df['day_of_week'] = df[date_col].dt.dayofweek
        df['month'] = df[date_col].dt.month
        df['quarter'] = df[date_col].dt.quarter
        df['day_of_year'] = df[date_col].dt.dayofyear

        # 週期性特徵
        df['sin_day'] = np.sin(2 * np.pi * df['day_of_year'] / 365.25)
        df['cos_day'] = np.cos(2 * np.pi * df['day_of_year'] / 365.25)
    return df

def add_cross_features(df, close_col):
    """添加交叉特徵"""
    # 移動平均交叉 - 添加shift(1)避免未來洩漏
    df['ma_cross_5_10'] = ((df['ma_5'] - df['ma_10']) / df[close_col]).shift(1)
    df['ma_cross_10_20'] = ((df['ma_10'] - df['ma_20']) / df[close_col]).shift(1)

    # RSI 和移動平均交叉 - 添加shift(1)避免未來洩漏
    df['rsi_ma_cross'] = (df['rsi_14'] - df['ma_10']).shift(1)

    # 波動率和趨勢交叉 - 添加shift(1)避免未來洩漏
    trend_col = f'{close_col}_trend_10'
    vol_col = f'{close_col}_volatility_10'
    if trend_col in df.columns and vol_col in df.columns:
        df['vol_trend_cross'] = (df[vol_col] * df[trend_col]).shift(1)

    # 技術指標組合 - 添加shift(1)保持一致性
    df['tech_score'] = ((df['rsi_14'] - 50) / 50 + df['bb_z'] + df['cci'] / 100).shift(1)
    return df

def add_additional_features(df, close_col, windows=[3, 5, 10, 20], bb_window=20):
    """添加額外特徵"""
    for w in windows:
        df[f'ma_{w}'] = df[close_col].rolling(window=w).mean().shift(1)
        df[f'return_{w}'] = df[close_col].pct_change(periods=w).shift(1)
        df[f'volatility_{w}'] = df[close_col].rolling(window=w).std().shift(1)

    # 布林通道
    df['bb_ma'] = df[close_col].rolling(window=bb_window).mean().shift(1)
    df['bb_std'] = df[close_col].rolling(window=bb_window).std().shift(1)
    df['bb_upper'] = (df['bb_ma'] + 2 * df['bb_std']).shift(1)
    df['bb_lower'] = (df['bb_ma'] - 2 * df['bb_std']).shift(1)
    df['bb_width'] = (df['bb_upper'] - df['bb_lower']).shift(1)
    df['bb_z'] = ((df[close_col] - df['bb_ma']) / df['bb_std']).shift(1)
    return df

def save_features(df, file_path='data_features.csv'):
    """儲存特徵工程結果"""
    df.to_csv(file_path, index=False)

def add_advanced_features(df, close_col):
    """添加高級特徵"""
    # Hurst Exponent (趨勢持續性)
    def hurst_exponent(ts):
        lags = range(2, 100)
        tau = [np.sqrt(np.std(np.subtract(ts[lag:], ts[:-lag]))) for lag in lags]
        poly = np.polyfit(np.log(lags), np.log(tau), 1)
        return poly[0] * 2.0

    df['hurst_exponent'] = df[close_col].rolling(window=100).apply(hurst_exponent).shift(1)

    # Fractal Dimension
    def fractal_dimension(ts):
        lags = range(2, 20)
        n = len(ts)
        rs = []
        for lag in lags:
            if n > lag:
                chunks = [ts[i:i+lag] for i in range(0, n, lag)]
                rs_val = np.mean([np.std(chunk) / np.mean(chunk) for chunk in chunks if len(chunk) > 0])
                rs.append(rs_val)
        if len(rs) > 1:
            poly = np.polyfit(np.log(lags[:len(rs)]), np.log(rs), 1)
            return 2 - poly[0]
        return np.nan

    df['fractal_dimension'] = df[close_col].rolling(window=50).apply(fractal_dimension).shift(1)

    # Entropy-based features
    def sample_entropy(ts, m=2, r=0.2):
        n = len(ts)
        if n < m + 1:
            return np.nan

        def phi(m):
            x = [[ts[j:j+m] for j in range(n - m + 1)] for _ in range(n - m + 1)]
            c = [sum(1 for j in range(len(x[i])) if np.max(np.abs(x[i][0] - x[i][j])) <= r) / (n - m + 1)
                 for i in range(n - m + 1)]
            return sum(c) / (n - m + 1)

        return -np.log(phi(m+1) / phi(m)) if phi(m) > 0 else np.nan

    df['sample_entropy'] = df[close_col].rolling(window=30).apply(lambda x: sample_entropy(x, m=2, r=0.2*np.std(x))).shift(1)

def clean_features(df):
    """清理特徵數據，處理無限值和 NaN"""
    # 替換無限值
    df = df.replace([np.inf, -np.inf], np.nan)

    # 對於某些特徵，用合理的值替換 NaN
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        if df[col].isna().any():
            # 對於統計特徵，用前值填充或用 0 填充
            if 'std' in col or 'var' in col or 'cv' in col or 'sem' in col:
                df[col] = df[col].fillna(0)  # 標準差為 0 表示無變異
            elif 'return' in col or 'momentum' in col or 'roc' in col:
                df[col] = df[col].fillna(0)  # 回報率為 0
            elif 'skew' in col or 'kurt' in col:
                df[col] = df[col].fillna(0)  # 偏度和峰度為 0
            elif 'autocorr' in col:
                df[col] = df[col].fillna(0)  # 自相關為 0
            elif 'hurst' in col or 'fractal' in col or 'entropy' in col:
                df[col] = df[col].fillna(0.5)  # 中性值
            else:
                # 對於其他特徵，用前值填充
                df[col] = df[col].ffill().fillna(0)

    return df

def main():
    """主函數 - 特徵工程"""
    # 數據處理
    df, close_col = load_price_data()

    # 添加統計特徵
    df = add_statistical_features(df, close_col, N=10)

    # 添加額外特徵
    df = add_additional_features(df, close_col)

    # 添加技術指標
    df = add_technical_indicators(df, close_col)

    # 添加價格模式
    df = add_price_patterns(df, close_col)

    # 添加市場結構
    df = add_market_structure(df, close_col)

    # 添加風險特徵
    df = add_risk_features(df, close_col)

    # 添加時間特徵
    df = add_temporal_features(df)

    # 添加交叉特徵
    df = add_cross_features(df, close_col)

    # 清理特徵數據
    df = clean_features(df)

    # 儲存特徵工程結果
    save_features(df, 'data/data_features.csv')

    print(f"特徵工程完成，共生成 {len(df.columns)} 個特徵")
    print(f"數據已儲存至 data/data_features.csv")
    """清理特徵數據，處理無限值和 NaN"""
    # 替換無限值
    df = df.replace([np.inf, -np.inf], np.nan)

    # 對於某些特徵，用合理的值替換 NaN
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        if df[col].isna().any():
            # 對於統計特徵，用前值填充或用 0 填充
            if 'std' in col or 'var' in col or 'cv' in col or 'sem' in col:
                df[col] = df[col].fillna(0)  # 標準差為 0 表示無變異
            elif 'return' in col or 'momentum' in col or 'roc' in col:
                df[col] = df[col].fillna(0)  # 回報率為 0
            elif 'skew' in col or 'kurt' in col:
                df[col] = df[col].fillna(0)  # 偏度和峰度為 0
            elif 'autocorr' in col:
                df[col] = df[col].fillna(0)  # 自相關為 0
            elif 'hurst' in col or 'fractal' in col or 'entropy' in col:
                df[col] = df[col].fillna(0.5)  # 中性值
            else:
                # 對於其他特徵，用前值填充
                df[col] = df[col].ffill().fillna(0)

    return df

if __name__ == "__main__":
    main()