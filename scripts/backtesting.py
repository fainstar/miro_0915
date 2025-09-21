# backtesting.py
# 回測模組（含波段高低點標記功能）

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# ===============================
# 高低點標記函式
# ===============================
def mark_swing_points(df, price_col, N=10, freq=None):
    """
    標記波段高低點，提前一天。
    N: 前後窗口天數
    freq: 訊號間隔（天），若設為 None 則不限制
    """
    high_raw = (df[price_col] == df[price_col].rolling(window=2*N+1, center=True).max()).astype(int)
    low_raw = (df[price_col] == df[price_col].rolling(window=2*N+1, center=True).min()).astype(int)
    
    swing_high = high_raw.shift(1, fill_value=0)
    swing_low = low_raw.shift(1, fill_value=0)

    # 訊號頻率限制：每 freq 天最多一個訊號
    if freq is not None:
        last_high = -freq
        last_low = -freq
        for i in range(len(swing_high)):
            if swing_high.iloc[i] == 1:
                if i - last_high < freq:
                    swing_high.iloc[i] = 0
                else:
                    last_high = i
            if swing_low.iloc[i] == 1:
                if i - last_low < freq:
                    swing_low.iloc[i] = 0
                else:
                    last_low = i

    df['swing_high'] = swing_high
    df['swing_low'] = swing_low
    return df


# ===============================
# 回測：基於 swing_high / swing_low
# ===============================
def run_backtest(df, close_col, capital=100000, N=10, FREQ=10):
    """
    運行回測
    """
    # 標記波段點
    df = mark_swing_points(df, close_col, N=N, freq=FREQ)

    position = 0
    trade_log = []
    asset_list = []
    profits = []
    buy_price = 0

    for i, row in df.iterrows():
        # 買進訊號
        if row['swing_low'] == 1 and position == 0:
            if i + 1 < len(df):
                next_open = df.iloc[i+1]['Open']
                position = capital // next_open
                capital -= position * next_open
                buy_price = next_open
                trade_log.append(f"{df.iloc[i+1]['Date']} 買入 {position} 股 @ {next_open}")
        # 賣出訊號
        elif row['swing_high'] == 1 and position > 0:
            if i + 1 < len(df):
                next_open = df.iloc[i+1]['Open']
                profit = position * (next_open - buy_price)
                profits.append(profit)
                capital += position * next_open
                trade_log.append(f"{df.iloc[i+1]['Date']} 賣出 {position} 股 @ {next_open}")
                position = 0

        # 計算每日資產
        asset = capital + position * row[close_col]
        asset_list.append(asset)

    # 最後一天結算
    if position > 0:
        final_price = df.iloc[-1][close_col]
        profit = position * (final_price - buy_price)
        profits.append(profit)
        capital += position * final_price
        trade_log.append(f"{df.iloc[-1]['Date']} 結算 {position} 股 @ {final_price}")
        position = 0
        asset_list[-1] = capital

    return trade_log, capital, asset_list, profits


# ===============================
# 回測：基於預測訊號
# ===============================
def backtest_signals(df, test_idx, pred_high, pred_low, close_col='Close', open_col='Open', initial_capital=100000):
    """
    基於預測訊號的回測
    """
    capital = initial_capital
    position = 0
    trade_log = []
    for i, idx in enumerate(test_idx):
        # 買進訊號
        if pred_low[i] == 1 and position == 0:
            if idx + 1 < len(df):
                next_open = df.iloc[idx+1][open_col]
                position = capital // next_open
                capital -= position * next_open
                trade_log.append(f"{df.iloc[idx+1]['Date']} 買入 {position} 股 @ {next_open}")
        # 賣出訊號
        elif pred_high[i] == 1 and position > 0:
            if idx + 1 < len(df):
                next_open = df.iloc[idx+1][open_col]
                capital += position * next_open
                trade_log.append(f"{df.iloc[idx+1]['Date']} 賣出 {position} 股 @ {next_open}")
                position = 0
    # 最後一天結算
    if position > 0:
        capital += position * df.iloc[test_idx[-1]][close_col]
        trade_log.append(f"{df.iloc[test_idx[-1]]['Date']} 結算 {position} 股 @ {df.iloc[test_idx[-1]][close_col]}")
        position = 0
    print("\n測試集預測訊號回測結果：")
    for log in trade_log:
        print(log)
    print(f"最終資金：{capital}")
    return capital


# ===============================
# 計算回測指標
# ===============================
def calculate_metrics(initial_capital, final_capital, asset_list, profits, total_days):
    """
    計算回測指標
    """
    num_trades = len(profits)
    win_rate = (sum(1 for p in profits if p > 0) / num_trades * 100) if num_trades > 0 else 0

    # 年化報酬率
    annualized_return = (final_capital / initial_capital) ** (365 / total_days) - 1 if total_days > 0 else 0

    # 最大回撤
    peak = initial_capital
    max_drawdown = 0
    for asset in asset_list:
        if asset > peak:
            peak = asset
        drawdown = (peak - asset) / peak
        if drawdown > max_drawdown:
            max_drawdown = drawdown

    # 夏普比率（假設無風險利率為0）
    if len(asset_list) > 1:
        daily_returns = np.diff(asset_list) / asset_list[:-1]
        sharpe_ratio = np.mean(daily_returns) / np.std(daily_returns) * np.sqrt(252) if np.std(daily_returns) > 0 else 0
    else:
        sharpe_ratio = 0

    return {
        '交易筆數': num_trades,
        '勝率 (%)': win_rate,
        '年化報酬率 (%)': annualized_return * 100,
        '最大回撤 (%)': max_drawdown * 100,
        '夏普比率': sharpe_ratio
    }
def plot_results(df, close_col, trade_log):
    """
    繪製結果圖表
    """
    plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 提取買賣點
    buy_x, buy_y = [], []
    sell_x, sell_y = [], []
    cur_capital = 100000
    cur_position = 0
    asset_list = []

    for i, row in df.iterrows():
        # 買進
        if row['swing_low'] == 1 and cur_position == 0 and i + 1 < len(df):
            next_open = df.iloc[i+1]['Open']
            cur_position = cur_capital // next_open
            cur_capital -= cur_position * next_open
            buy_x.append(df.iloc[i+1]['Date'])
            buy_y.append(next_open)
        # 賣出
        elif row['swing_high'] == 1 and cur_position > 0 and i + 1 < len(df):
            next_open = df.iloc[i+1]['Open']
            cur_capital += cur_position * next_open
            sell_x.append(df.iloc[i+1]['Date'])
            sell_y.append(next_open)
            cur_position = 0
        # 資產計算
        asset = cur_capital + cur_position * row[close_col]
        asset_list.append(asset)

    # 最後一天結算
    if cur_position > 0:
        asset_list[-1] = cur_capital + cur_position * df.iloc[-1][close_col]

    df['Date'] = pd.to_datetime(df['Date'])

    # 價格圖
    plt.figure(figsize=(12,6))
    plt.plot(df['Date'], df[close_col], label='收盤價')
    plt.scatter(pd.to_datetime(buy_x), buy_y, color='green', marker='^', label='買進')
    plt.scatter(pd.to_datetime(sell_x), sell_y, color='red', marker='v', label='賣出')
    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=20))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    plt.xticks(rotation=45)
    plt.legend()
    plt.title('資產價格與買賣點')
    plt.tight_layout()
    plt.show()

    # 資產變化圖
    plt.figure(figsize=(12,4))
    plt.plot(df['Date'], asset_list, label='資產變化', color='blue')
    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=20))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    plt.xticks(rotation=45)
    plt.legend()
    plt.title('資產變化曲線')
    plt.tight_layout()
    plt.show()


# ===============================
# 測試主程式
# ===============================
def main():
    # 指定輸入/輸出檔案路徑
    input_csv = "data/data_features.csv"       # 你要用的資料檔
    output_csv = "data/data_final.csv"  # 存結果的路徑
    log_file = "backtest_log.txt"  # 回測日誌檔案

    # 讀取資料
    df = pd.read_csv(input_csv)

    # 添加高低點標記
    df = mark_swing_points(df, 'Close', N=10, freq=10)

    # 進行回測評估
    trade_log, final_capital, asset_list, profits = run_backtest(df, 'Close', capital=100000, N=10, FREQ=10)

    # 計算指標
    total_days = len(df)
    metrics = calculate_metrics(100000, final_capital, asset_list, profits, total_days)

    # 寫入 log 文件
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write("回測結果摘要\n")
        f.write("=" * 20 + "\n")
        for key, value in metrics.items():
            f.write(f"{key}: {value:.2f}\n")
        f.write(f"\n最終資金: {final_capital:.2f}\n")
        f.write(f"\n交易日誌:\n")
        for log in trade_log:
            f.write(log + "\n")

    print(f"回測完成，結果已存到 {log_file}")

    # 儲存含預測結果的 CSV
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"數據已存到：{output_csv}")

if __name__ == "__main__":
    main()