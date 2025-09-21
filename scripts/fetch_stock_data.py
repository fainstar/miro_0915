import yfinance as yf
import pandas as pd
import os

def fetch_and_save_stock(ticker_symbol: str, years: int = 5, filename: str = None):
    """
    抓取指定股票的歷史資料，修正格式後保存到 CSV。
    
    :param ticker_symbol: 股票代號 (例如 'AAPL')
    :param years: 要抓取的年數 (預設 5)
    :param filename: 輸出檔名 (預設 {ticker_symbol}_{years}y_data.csv)
    """
    if filename is None:
        filename = f"data/{ticker_symbol}_{years}y_data.csv"

    # 如果檔案已存在，先刪掉避免舊資料殘留
    if os.path.exists(filename):
        os.remove(filename)

    # 抓取資料
    ticker = yf.Ticker(ticker_symbol)
    data = ticker.history(period=f"{years}y")

    # 轉換 index 為欄位
    data.reset_index(inplace=True)

    # 修正日期格式：移除時間和時區，只保留日期
    data['Date'] = data['Date'].astype(str).str.split(' ').str[0]

    # 將價格欄位取到小數點第六位
    price_columns = ['Open', 'High', 'Low', 'Close']
    for col in price_columns:
        if col in data.columns:
            data[col] = data[col].round(6)

    # 輸出 CSV
    data.to_csv(filename, index=False)

    print(f"股票 {ticker_symbol} 的 {years} 年資料已成功抓取並保存到 {filename}")

if __name__ == "__main__":
    fetch_and_save_stock("00631L.TW", years=10, filename="data/data.csv")
