#!/usr/bin/env python3
"""
股票数据可视化脚本
读取data目录下的CSV文件并生成折线图
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import os


def load_stock_data(file_path):
    """加载股票数据CSV文件"""
    print(f"正在加载数据: {file_path}")

    df = pd.read_csv(file_path)

    # 转换时间戳
    df['timestamps'] = pd.to_datetime(df['timestamps'])

    # 检查必需列
    required_columns = ['timestamps', 'open', 'high', 'low', 'close', 'volume', 'amount']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"缺少必需列: {missing_columns}")

    print(f"成功加载 {len(df)} 行数据")
    print(f"时间范围: {df['timestamps'].min()} 到 {df['timestamps'].max()}")

    return df


def create_price_volume_chart(df, stock_symbol, output_path):
    """创建价格和成交量图表"""
    print(f"正在为 {stock_symbol} 生成图表...")

    # 创建图表
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(15, 10), sharex=True,
        gridspec_kw={'height_ratios': [3, 1]}
    )

    # 时间数据
    times = df['timestamps']
    prices = df['close']
    volumes = df['volume']

    # 价格图表
    ax1.plot(times, prices, color='royalblue', linewidth=2, label='收盘价')

    # 添加OHLC阴影区域
    ax1.fill_between(times, df['low'], df['high'],
                     color='lightblue', alpha=0.3, label='价格区间')

    # 添加开盘价和收盘价线
    ax1.plot(times, df['open'], color='orange', linewidth=1, alpha=0.7, label='开盘价')
    ax1.plot(times, df['close'], color='red', linewidth=1, alpha=0.7, label='收盘价')

    ax1.set_title(f'{stock_symbol} 股票价格走势图', fontsize=16, weight='bold')
    ax1.set_ylabel('价格', fontsize=12)
    ax1.legend(loc='upper left')
    ax1.grid(True, linestyle='--', alpha=0.7)

    # 格式化价格轴
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.2f}'))

    # 成交量图表
    # 根据价格涨跌设置颜色
    colors = ['red' if prices.iloc[i] < prices.iloc[i-1] else 'green'
              for i in range(1, len(prices))]
    colors.insert(0, 'green')  # 第一个数据点

    # 计算合适的柱状图宽度
    if len(times) > 1:
        time_diff = times.iloc[1] - times.iloc[0]
        width_hours = time_diff.total_seconds() / 3600
        bar_width = 0.8 * width_hours / 24  # 调整宽度
    else:
        bar_width = 0.03

    ax2.bar(times, volumes, color=colors, alpha=0.7, width=bar_width)
    ax2.set_ylabel('成交量', fontsize=12)
    ax2.set_xlabel('时间', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.7)

    # 格式化时间轴
    plt.xticks(rotation=45)

    # 调整布局
    plt.tight_layout()

    # 保存图表
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"图表已保存: {output_path}")


def create_technical_chart(df, stock_symbol, output_path):
    """创建技术分析图表"""
    print(f"正在为 {stock_symbol} 生成技术分析图表...")

    # 创建图表
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(15, 12), sharex=True,
        gridspec_kw={'height_ratios': [2, 1, 1]}
    )

    times = df['timestamps']
    prices = df['close']

    # 主价格图表
    ax1.plot(times, prices, color='navy', linewidth=2, label='收盘价')

    # 计算移动平均线
    ma5 = prices.rolling(window=5).mean()
    ma20 = prices.rolling(window=20).mean()

    ax1.plot(times, ma5, color='orange', linewidth=1, label='5周期均线')
    ax1.plot(times, ma20, color='red', linewidth=1, label='20周期均线')

    ax1.set_title(f'{stock_symbol} 技术分析图表', fontsize=16, weight='bold')
    ax1.set_ylabel('价格', fontsize=12)
    ax1.legend(loc='upper left')
    ax1.grid(True, linestyle='--', alpha=0.7)

    # RSI指标
    def calculate_rsi(prices, window=14):
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    rsi = calculate_rsi(prices)
    ax2.plot(times, rsi, color='purple', linewidth=1, label='RSI')
    ax2.axhline(y=70, color='red', linestyle='--', alpha=0.7, label='超买线 (70)')
    ax2.axhline(y=30, color='green', linestyle='--', alpha=0.7, label='超卖线 (30)')
    ax2.set_ylabel('RSI', fontsize=12)
    ax2.set_ylim(0, 100)
    ax2.legend(loc='upper left')
    ax2.grid(True, linestyle='--', alpha=0.7)

    # MACD指标
    def calculate_macd(prices):
        exp1 = prices.ewm(span=12).mean()
        exp2 = prices.ewm(span=26).mean()
        macd = exp1 - exp2
        signal = macd.ewm(span=9).mean()
        histogram = macd - signal
        return macd, signal, histogram

    macd, signal, histogram = calculate_macd(prices)
    ax3.plot(times, macd, color='blue', linewidth=1, label='MACD')
    ax3.plot(times, signal, color='red', linewidth=1, label='信号线')
    ax3.bar(times, histogram, color=np.where(histogram >= 0, 'green', 'red'),
            alpha=0.5, width=0.02, label='柱状图')
    ax3.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax3.set_ylabel('MACD', fontsize=12)
    ax3.set_xlabel('时间', fontsize=12)
    ax3.legend(loc='upper left')
    ax3.grid(True, linestyle='--', alpha=0.7)

    # 格式化时间轴
    plt.xticks(rotation=45)

    # 调整布局
    plt.tight_layout()

    # 保存图表
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"技术分析图表已保存: {output_path}")


def create_simple_line_chart(df, stock_symbol, output_path):
    """创建简单的折线图（类似prediction_chart格式）"""
    print(f"正在为 {stock_symbol} 生成简单折线图...")

    # 创建图表
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(15, 10), sharex=True,
        gridspec_kw={'height_ratios': [3, 1]}
    )

    times = df['timestamps']
    prices = df['close']
    volumes = df['volume']

    # 价格折线图
    ax1.plot(times, prices, color='royalblue', linewidth=2, label='收盘价')
    ax1.set_title(f'{stock_symbol} 价格走势', fontsize=16, weight='bold')
    ax1.set_ylabel('价格', fontsize=12)
    ax1.legend(loc='upper left')
    ax1.grid(True, linestyle='--', alpha=0.7)

    # 成交量柱状图
    ax2.bar(times, volumes, color='skyblue', alpha=0.7, width=0.03)
    ax2.set_ylabel('成交量', fontsize=12)
    ax2.set_xlabel('时间', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.7)

    # 格式化时间轴
    plt.xticks(rotation=45)

    # 调整布局
    plt.tight_layout()

    # 保存图表
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"简单折线图已保存: {output_path}")


def main():
    """主函数"""
    print("=" * 60)
    print("股票数据可视化工具")
    print("=" * 60)

    # 数据目录
    data_path = Path("data")

    # 查找所有股票CSV文件
    stock_files = list(data_path.glob("stock_*.csv"))

    if not stock_files:
        print("在data目录中未找到股票数据文件!")
        return

    print(f"找到 {len(stock_files)} 个股票数据文件:")
    for file in stock_files:
        print(f"  - {file.name}")

    # 处理每个文件
    for stock_file in stock_files:
        try:
            print(f"\n{'='*50}")
            print(f"处理文件: {stock_file.name}")
            print(f"{'='*50}")

            # 从文件名提取股票代码
            stock_symbol = stock_file.stem.split('_')[1]

            # 加载数据
            df = load_stock_data(stock_file)

            # 创建输出目录
            output_dir = Path("charts")
            output_dir.mkdir(exist_ok=True)

            # 生成不同类型的图表

            # 1. 简单折线图（类似prediction_chart格式）
            simple_chart_path = output_dir / f"simple_chart_{stock_symbol}.png"
            create_simple_line_chart(df, stock_symbol, simple_chart_path)

            # 2. 价格成交量图表
            price_volume_path = output_dir / f"price_volume_{stock_symbol}.png"
            create_price_volume_chart(df, stock_symbol, price_volume_path)

            # 3. 技术分析图表
            technical_path = output_dir / f"technical_{stock_symbol}.png"
            create_technical_chart(df, stock_symbol, technical_path)

            # 显示数据统计
            print(f"\n{stock_symbol} 数据统计:")
            print(f"  数据点数: {len(df)}")
            print(f"  价格范围: {df['close'].min():.2f} - {df['close'].max():.2f}")
            print(f"  平均价格: {df['close'].mean():.2f}")
            print(f"  总成交量: {df['volume'].sum():,.0f}")

        except Exception as e:
            print(f"处理文件 {stock_file.name} 时出错: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\n{'='*60}")
    print("所有图表生成完成!")
    print("图表保存在 'charts' 目录中")
    print("=" * 60)


if __name__ == '__main__':
    main()