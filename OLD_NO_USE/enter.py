
# --- 機器學習範例 ---
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import sys
import os
sys.path.append('../scripts')
from swing_points import mark_swing_points
from backtesting import run_backtest, plot_results

df_ml = pd.read_csv('data/data_features.csv')

# 選擇特徵（排除目標與非數值欄位）
exclude_cols = ['Date', 'swing_high', 'swing_low']
feature_cols = [c for c in df_ml.columns if c not in exclude_cols and df_ml[c].dtype in [np.float64, np.int64]]

# 目標可選 swing_high 或 swing_low
target = 'swing_high'  # 你可改成 'swing_low'
X = df_ml[feature_cols].fillna(0)
y = df_ml[target]

# 分割訓練/測試集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# 建立模型
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# 預測與評分
y_pred = clf.predict(X_test)
print(f"\n機器學習預測 {target} 結果：")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
import pandas as pd


df = pd.read_csv('data/data.csv')

# 自動偵測收盤價欄位
close_col = None
for col in df.columns:
	if col.lower() == 'close' or '收' in col:
		close_col = col
		break
if close_col is None:
	raise Exception('找不到收盤價欄位')

# === 時間窗口統計學特徵（僅用過去資料，避免未來洩漏） ===
N = 10  # 時間窗口天數，可依需求調整
df[f'{close_col}_mean_{N}'] = df[close_col].rolling(window=N).mean().shift(1)
df[f'{close_col}_std_{N}'] = df[close_col].rolling(window=N).std().shift(1)
df[f'{close_col}_max_{N}'] = df[close_col].rolling(window=N).max().shift(1)
df[f'{close_col}_min_{N}'] = df[close_col].rolling(window=N).min().shift(1)
df[f'{close_col}_skew_{N}'] = df[close_col].rolling(window=N).skew().shift(1)
df[f'{close_col}_kurt_{N}'] = df[close_col].rolling(window=N).kurt().shift(1)
df[f'{close_col}_return_{N}'] = df[close_col].pct_change(periods=N).shift(1)
# 你可依需求再加其他特徵



# 使用函數標記
N = 10  # 可調整
FREQ = 10  # 訊號間隔天數，可自訂 None 或數字
df = mark_swing_points(df, close_col, N=N, freq=FREQ)


# 回測：以訊號產生後的隔天開盤價成交
trade_log, final_capital = run_backtest(df, close_col, capital=100000, N=N, FREQ=FREQ)

# 繪圖
plot_results(df, close_col, trade_log)


# --- 特徵工程 ---
windows = [3, 5, 10, 20]
for w in windows:
	# 均線
	df[f'ma_{w}'] = df[close_col].rolling(window=w).mean()
	# 漲跌幅
	df[f'return_{w}'] = df[close_col].pct_change(periods=w)
	# 波動率
	df[f'volatility_{w}'] = df[close_col].rolling(window=w).std()

# 布林通道（以20日為例，可調整）
bb_window = 20
df['bb_ma'] = df[close_col].rolling(window=bb_window).mean()
df['bb_std'] = df[close_col].rolling(window=bb_window).std()
df['bb_upper'] = df['bb_ma'] + 2 * df['bb_std']
df['bb_lower'] = df['bb_ma'] - 2 * df['bb_std']
df['bb_width'] = df['bb_upper'] - df['bb_lower']
df['bb_z'] = (df[close_col] - df['bb_ma']) / df['bb_std']

# 儲存特徵工程結果
df.to_csv('data_features.csv', index=False)