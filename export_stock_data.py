
import akshare as ak
import pandas as pd
from datetime import datetime
import os

def export_stock_data_to_csv(symbol, start_date, end_date,period):
    """
    调用 akshare 获取股票数据，并将其转换为与 data 文件夹中 CSV 文件相同的格式
    """
    try:
        # 调用 akshare 获取股票数据
        stock_data = ak.stock_zh_a_hist_min_em(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            period=period,
            adjust=""
        )

        print(f"成功获取数据，共 {len(stock_data)} 行")

        # 创建新的 DataFrame 以匹配目标 CSV 格式
        # 目标格式: timestamps,open,high,low,close,volume,amount

        # 映射列名
        column_mapping = {
            '时间': 'timestamps',
            '开盘': 'open',
            '最高': 'high',
            '最低': 'low',
            '收盘': 'close',
            '成交量': 'volume',
            '成交额': 'amount'
        }

        # 选择需要的列并重命名
        formatted_data = stock_data[['时间', '开盘', '最高', '最低', '收盘', '成交量', '成交额']].copy()
        formatted_data = formatted_data.rename(columns=column_mapping)

        # 确保数据目录存在
        data_dir = 'data'
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)

        # 生成文件名（包含当前时间戳）
        current_time = datetime.now().strftime('%Y%m%d%H%M%S')
        filename = f"stock_{symbol}_{period}_{current_time}.csv"
        filepath = os.path.join(data_dir, filename)

        # 保存为 CSV 文件
        formatted_data.to_csv(filepath, index=False)

        print(f"数据已成功导出到: {filepath}")
        print(f"文件包含 {len(formatted_data)} 行数据")
        print("\n数据预览:")
        print(formatted_data.head())

        return filepath

    except Exception as e:
        print(f"错误: {e}")
        return None

if __name__ == "__main__":
    export_stock_data_to_csv("002049","2025-01-01 09:00:00","2025-10-18 12:00:00","5")