import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime, timedelta
import yfinance as yf
import requests
from add_features import (
    load_price_data, add_statistical_features, add_additional_features,
    add_technical_indicators, add_price_patterns, add_market_structure,
    add_risk_features, add_temporal_features, add_cross_features,
    clean_features
)

def update_stock_data(ticker_symbol="00631L.TW", years=10, filename=None):
    """
    更新股票資料
    """
    if filename is None:
        # 動態確定正確的data目錄路徑
        script_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.dirname(script_dir)
        filename = os.path.join(parent_dir, "data", "data.csv")

    print(f"開始更新股票資料: {ticker_symbol}")
    print(f"數據將保存到: {filename}")

    # 確保目錄存在
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    print(f"開始更新股票資料: {ticker_symbol}")

    # 如果檔案已存在，先讀取現有資料
    if os.path.exists(filename):
        existing_df = pd.read_csv(filename)
        existing_df['Date'] = pd.to_datetime(existing_df['Date'])
        last_date = existing_df['Date'].max()
        print(f"現有資料最後日期: {last_date}")

        # 只抓取新資料
        start_date = last_date + timedelta(days=1)
        end_date = datetime.now()

        if start_date >= end_date:
            print("資料已是最新，無需更新")
            return existing_df

        print(f"抓取新資料從 {start_date.date()} 到 {end_date.date()}")
        ticker = yf.Ticker(ticker_symbol)
        new_data = ticker.history(start=start_date, end=end_date)

        if new_data.empty:
            print("無新資料")
            return existing_df

        # 轉換格式
        new_data.reset_index(inplace=True)
        new_data['Date'] = new_data['Date'].astype(str).str.split(' ').str[0]
        new_data['Date'] = pd.to_datetime(new_data['Date'])

        # 合併資料
        combined_df = pd.concat([existing_df, new_data], ignore_index=True)
        combined_df = combined_df.drop_duplicates(subset='Date', keep='last')
        combined_df = combined_df.sort_values('Date').reset_index(drop=True)

        # 將價格欄位取到小數點第六位
        price_columns = ['Open', 'High', 'Low', 'Close']
        for col in price_columns:
            if col in combined_df.columns:
                combined_df[col] = combined_df[col].round(6)

        combined_df.to_csv(filename, index=False)
        print(f"資料更新完成，共 {len(combined_df)} 筆記錄")
        return combined_df

    else:
        # 如果沒有現有檔案，抓取完整資料
        print(f"無現有資料，抓取完整 {years} 年資料")
        ticker = yf.Ticker(ticker_symbol)
        data = ticker.history(period=f"{years}y")

        data.reset_index(inplace=True)
        data['Date'] = data['Date'].astype(str).str.split(' ').str[0]

        price_columns = ['Open', 'High', 'Low', 'Close']
        for col in price_columns:
            if col in data.columns:
                data[col] = data[col].round(6)

        data.to_csv(filename, index=False)
        print(f"完整資料抓取完成，共 {len(data)} 筆記錄")
        return data

def perform_feature_engineering(df, close_col='Close'):
    """
    執行特徵工程
    """
    print("開始特徵工程...")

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

    print(f"特徵工程完成，共生成 {len(df.columns)} 個特徵")
    return df

def load_model(model_path):
    """
    加載模型和標準化器
    """
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    return model_data['model'], model_data['scaler']

def make_predictions(df, feature_cols, model_high, scaler_high, model_low, scaler_low, threshold=0.12):
    """
    使用模型進行預測
    """
    print("開始預測...")

    # 準備特徵數據
    X = df[feature_cols].fillna(df[feature_cols].mean())

    # 預測高點
    X_scaled = scaler_high.transform(X)
    if hasattr(X, 'columns'):
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)

    proba_high = model_high.predict_proba(X_scaled)[:, 1]
    pred_high = (proba_high >= threshold).astype(int)

    # 預測低點
    X_scaled = scaler_low.transform(X)
    if hasattr(X, 'columns'):
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)

    proba_low = model_low.predict_proba(X_scaled)[:, 1]
    pred_low = (proba_low >= threshold).astype(int)

    # 添加預測結果到數據框
    df['pred_swing_high_proba'] = proba_high
    df['pred_swing_high'] = pred_high
    df['pred_swing_low_proba'] = proba_low
    df['pred_swing_low'] = pred_low

    print("預測完成")
    return df

def send_discord_notification(report_content, webhook_url, ticker_symbol="00631L"):
    """
    發送報告到Discord webhook (Embed格式)
    """
    try:
        # 解析報告內容
        lines = report_content.strip().split('\n')

        # 提取基本信息
        title = f"📊 股票預測日報 - {ticker_symbol}"
        description = "🤖 自動化股票預測系統報告"

        # 解析數據統計
        data_stats = ""
        prediction_results = ""
        high_signals = []
        low_signals = []

        current_section = ""
        for line in lines:
            line = line.strip()
            if "數據統計:" in line:
                current_section = "stats"
            elif "最新預測結果:" in line:
                current_section = "prediction"
            elif "近期高點訊號 (近5個):" in line:
                current_section = "high_signals"
            elif "近期低點訊號 (近5個):" in line:
                current_section = "low_signals"
            elif line.startswith("- ") and current_section == "stats":
                data_stats += line + "\n"
            elif line.startswith("- ") and current_section == "prediction":
                prediction_results += line + "\n"
            elif line.startswith("- ") and current_section == "high_signals":
                high_signals.append(line.replace("- ", ""))
            elif line.startswith("- ") and current_section == "low_signals":
                low_signals.append(line.replace("- ", ""))

        # 創建Embed
        embed = {
            "title": title,
            "description": description,
            "color": 0x00ff00,  # 綠色
            "fields": [],
            "footer": {
                "text": "🤖 股票預測機器人 | 數據來源: Yahoo Finance"
            },
            "timestamp": datetime.now().isoformat()
        }

        # 添加數據統計字段
        if data_stats:
            embed["fields"].append({
                "name": "📈 數據統計",
                "value": data_stats[:1024],  # Discord字段值限制1024字符
                "inline": False
            })

        # 添加預測結果字段
        if prediction_results:
            embed["fields"].append({
                "name": "🎯 最新預測結果",
                "value": prediction_results[:1024],
                "inline": False
            })

        # 添加高點訊號
        if high_signals:
            high_signals_text = "\n".join(high_signals[:5])  # 只顯示前5個
            embed["fields"].append({
                "name": "📈 近期高點訊號",
                "value": high_signals_text[:1024] or "無高點訊號",
                "inline": True
            })

        # 添加低點訊號
        if low_signals:
            low_signals_text = "\n".join(low_signals[:5])  # 只顯示前5個
            embed["fields"].append({
                "name": "📉 近期低點訊號",
                "value": low_signals_text[:1024] or "無低點訊號",
                "inline": True
            })

        # 構建最終消息
        data = {
            "username": "📊 股票預測機器人",
            "avatar_url": "https://i.imgur.com/4M34hi2.png",
            "embeds": [embed]
        }

        response = requests.post(webhook_url, json=data)
        response.raise_for_status()

        print("✅ Discord Embed通知發送成功")
        return True

    except Exception as e:
        print(f"❌ Discord Embed通知發送失敗: {e}")
        # 如果Embed失敗，回退到普通文本消息
        try:
            fallback_data = {
                "content": f"```\n{report_content[:1900]}\n```",
                "username": "股票預測機器人"
            }
            response = requests.post(webhook_url, json=fallback_data)
            response.raise_for_status()
            print("✅ Discord普通文本通知發送成功 (Embed回退)")
            return True
        except Exception as fallback_error:
            print(f"❌ Discord通知完全失敗: {fallback_error}")
            return False

def generate_report(df, report_path="daily_report.txt", discord_webhook=None, ticker_symbol="00631L"):
    """
    生成報告
    """
    print("生成報告...")

    report_content = ""
    with open(report_path, 'w', encoding='utf-8') as f:
        header = "=" * 50 + "\n"
        header += f"股票預測日報 - {ticker_symbol}\n"
        header += "=" * 50 + "\n"
        header += f"生成時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"

        f.write(header)
        report_content += header

        # 基本統計
        stats = "數據統計:\n"
        stats += f"- 總記錄數: {len(df)}\n"
        stats += f"- 日期範圍: {df['Date'].min()} 到 {df['Date'].max()}\n"
        stats += f"- 最新收盤價: {df['Close'].iloc[-1]:.2f}\n\n"

        f.write(stats)
        report_content += stats

        # 預測統計
        latest_pred_high = df['pred_swing_high'].iloc[-1]
        latest_pred_low = df['pred_swing_low'].iloc[-1]
        latest_proba_high = df['pred_swing_high_proba'].iloc[-1]
        latest_proba_low = df['pred_swing_low_proba'].iloc[-1]

        prediction = "最新預測結果:\n"
        prediction += f"- 預測高點: {'是' if latest_pred_high == 1 else '否'} (概率: {latest_proba_high:.4f})\n"
        prediction += f"- 預測低點: {'是' if latest_pred_low == 1 else '否'} (概率: {latest_proba_low:.4f})\n\n"

        f.write(prediction)
        report_content += prediction

        # 最近訊號 (從新到舊排序，只顯示近5個)
        all_signals = df[['Date', 'Close', 'pred_swing_high', 'pred_swing_low']].copy()
        all_signals = all_signals.sort_values('Date', ascending=False)  # 從新到舊排序
        high_signals = all_signals[all_signals['pred_swing_high'] == 1].head(5)
        low_signals = all_signals[all_signals['pred_swing_low'] == 1].head(5)

        high_signal_text = "近期高點訊號 (近5個):\n"
        if not high_signals.empty:
            for _, row in high_signals.iterrows():
                high_signal_text += f"- {row['Date']}: 收盤價 {row['Close']:.2f}\n"
        else:
            high_signal_text += "- 無高點訊號\n"

        low_signal_text = "\n近期低點訊號 (近5個):\n"
        if not low_signals.empty:
            for _, row in low_signals.iterrows():
                low_signal_text += f"- {row['Date']}: 收盤價 {row['Close']:.2f}\n"
        else:
            low_signal_text += "- 無低點訊號\n"

        signals = high_signal_text + low_signal_text
        f.write(signals)
        report_content += signals

        footer = "\n" + "=" * 50 + "\n"
        footer += "報告生成完成\n"

        f.write(footer)
        report_content += footer

    print(f"報告已保存到 {report_path}")

    # 如果提供了Discord webhook，發送通知
    if discord_webhook:
        send_discord_notification(report_content, discord_webhook, ticker_symbol)
        
    print("生成報告...")

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 50 + "\n")
        f.write("股票預測日報\n")
        f.write("=" * 50 + "\n")
        f.write(f"生成時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # 基本統計
        f.write("數據統計:\n")
        f.write(f"- 總記錄數: {len(df)}\n")
        f.write(f"- 日期範圍: {df['Date'].min()} 到 {df['Date'].max()}\n")
        f.write(f"- 最新收盤價: {df['Close'].iloc[-1]:.2f}\n\n")

        # 預測統計
        latest_pred_high = df['pred_swing_high'].iloc[-1]
        latest_pred_low = df['pred_swing_low'].iloc[-1]
        latest_proba_high = df['pred_swing_high_proba'].iloc[-1]
        latest_proba_low = df['pred_swing_low_proba'].iloc[-1]

        f.write("最新預測結果:\n")
        f.write(f"- 預測高點: {'是' if latest_pred_high == 1 else '否'} (概率: {latest_proba_high:.4f})\n")
        f.write(f"- 預測低點: {'是' if latest_pred_low == 1 else '否'} (概率: {latest_proba_low:.4f})\n\n")

        # 最近訊號
        recent_signals = df.tail(30)[['Date', 'Close', 'pred_swing_high', 'pred_swing_low']].copy()
        high_signals = recent_signals[recent_signals['pred_swing_high'] == 1]
        low_signals = recent_signals[recent_signals['pred_swing_low'] == 1]

        f.write("最近30天高點訊號:\n")
        if not high_signals.empty:
            for _, row in high_signals.iterrows():
                f.write(f"- {row['Date']}: 收盤價 {row['Close']:.2f}\n")
        else:
            f.write("- 無高點訊號\n")

        f.write("\n最近30天低點訊號:\n")
        if not low_signals.empty:
            for _, row in low_signals.iterrows():
                f.write(f"- {row['Date']}: 收盤價 {row['Close']:.2f}\n")
        else:
            f.write("- 無低點訊號\n")

        f.write("\n" + "=" * 50 + "\n")
        f.write("報告生成完成\n")

    print(f"報告已保存到 {report_path}")

def main():
    """
    主函數
    """
    print("開始每日更新和預測流程...")

    # 股票代號
    ticker_symbol = "00631L"

    # 1. 更新股票資料
    df = update_stock_data(ticker_symbol=ticker_symbol)

    # 2. 檢查是否已有特徵工程數據
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    final_data_path = os.path.join(parent_dir, "data", "data_final.csv")
    if os.path.exists(final_data_path):
        print("使用現有的特徵工程數據...")
        df = pd.read_csv(final_data_path)
    else:
        print("進行特徵工程...")
        data_file = os.path.join(parent_dir, "data", "data.csv")
        df, close_col = load_price_data(data_file)
        df = perform_feature_engineering(df, close_col)

    # 3. 載入模型
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    try:
        model_high, scaler_high = load_model(os.path.join(parent_dir, "models", "model_high.pkl"))
        model_low, scaler_low = load_model(os.path.join(parent_dir, "models", "model_low.pkl"))
        print("模型載入成功")
    except FileNotFoundError:
        print("錯誤：找不到模型文件，請先執行訓練腳本")
        return

    # 確定特徵欄位（排除非特徵欄位）
    exclude_cols = ['Date', 'swing_high', 'swing_low', 'pred_swing_high', 'pred_swing_low',
                   'pred_swing_high_proba', 'pred_swing_low_proba']
    feature_cols = [c for c in df.columns if c not in exclude_cols and df[c].dtype in [np.float64, np.int64]]

    # 4. 進行預測
    df = make_predictions(df, feature_cols, model_high, scaler_high, model_low, scaler_low)

    # 5. 生成報告
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    discord_webhook = "https://discordapp.com/api/webhooks/1415227678633623562/qLO3VJTyVm88nETnQ80zP4caQ7pfoYCbBf7SAdyHVu5suJumwLquBJ-klqDHOWhXxYF5"
    generate_report(df, report_path=os.path.join(parent_dir, "daily_report.txt"), discord_webhook=discord_webhook, ticker_symbol=ticker_symbol)

    print("每日更新和預測流程完成！")

if __name__ == "__main__":
    main()