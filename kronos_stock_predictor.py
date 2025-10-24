#!/usr/bin/env python3
"""
Kronos Stock Predictor - 基于本地股票数据的预测脚本
使用Kronos模型对data目录下的股票CSV文件进行预测
"""

import os
import gc
import time
import json
import logging
from datetime import datetime, timezone, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from model import KronosTokenizer, Kronos, KronosPredictor


# --- Configuration ---
"""
配置参数说明：

路径配置：
- REPO_PATH: 项目根目录，自动检测当前脚本所在目录
- MODEL_PATH: Kronos模型文件存放路径，相对于项目根目录
- DATA_PATH: 股票数据CSV文件存放目录

模型配置：
- MODEL_NAME: Kronos模型名称，对应模型目录中的子目录名
- TOKENIZER_NAME: 分词器名称，对应分词器目录中的子目录名
- MAX_CONTEXT: 模型最大上下文长度，影响能处理的历史数据长度
- DEVICE: 推理设备，'cpu'适合小规模预测，'cuda'适合GPU加速

采样参数（影响预测质量）：
- TEMPERATURE: 温度参数，控制预测的随机性
  - 较低值（0.1-0.5）：更确定性的预测，适合趋势分析
  - 较高值（1.0-2.0）：更多样性的预测，适合探索不同可能性
- TOP_P: 核采样参数，保留概率质量前p%的token
  - 较低值（0.5-0.8）：更保守的预测
  - 较高值（0.9-1.0）：更全面的概率分布
- N_PREDICTIONS: 每个预测点的样本数量
  - 较少样本（10-20）：计算速度快，但统计意义较弱
  - 较多样本（30-50）：计算速度慢，但概率分布更准确
- VOL_TEMP_MULTIPLIER: 波动性预测温度倍数
  - 1.0：使用与主要预测相同的温度
  - >1.0：波动性预测使用更高温度，产生更多样化的波动性路径

数据窗口配置（针对5分钟数据）：
- HIST_POINTS: 历史数据点数，360个5分钟 = 30小时历史数据
- PRED_HORIZON: 预测周期数，48个5分钟 = 4小时预测范围
- VOL_WINDOW: 波动率计算窗口，48个5分钟 = 4小时短期波动率

时间换算参考：
- 1小时 = 12个5分钟周期
- 4小时 = 48个5分钟周期
- 24小时 = 288个5分钟周期
"""
Config = {
    # 路径配置
    "REPO_PATH": Path(__file__).parent.resolve(),  # 项目根目录路径
    "MODEL_PATH": "../Kronos_model",              # Kronos模型文件存放路径
    "DATA_PATH": "data",                          # 股票数据CSV文件存放目录

    # 模型配置
    "MODEL_NAME": "Kronos-base",                  # Kronos模型名称
    "TOKENIZER_NAME": "Kronos-Tokenizer-base",    # 分词器名称
    "MAX_CONTEXT": 512,                           # 模型最大上下文长度（序列长度）
    "DEVICE": "cpu",                              # 推理设备：cpu 或 cuda

    # 采样参数（影响预测的随机性和多样性）
    "TEMPERATURE": 0.5,                           # 温度参数：控制预测的随机性
    "TOP_P": 0.8,                                # 核采样参数：保留概率质量前95%的token
    "N_PREDICTIONS": 30,                          # 每个预测点的样本数量（用于概率分布）
    "VOL_TEMP_MULTIPLIER": 1.0,                   # 波动性预测温度倍数（1.0表示使用相同温度）

    # 数据窗口配置
    "HIST_POINTS": 360,                           # 历史数据点数（用于模型输入）
    "PRED_HORIZON": 48,                           # 预测周期数：48个5分钟周期 = 4小时
    "VOL_WINDOW": 48,                             # 波动率计算窗口：48个5分钟周期 = 4小时
}

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_model_configs():
    """加载模型配置参数"""
    tokenizer_name = Config["TOKENIZER_NAME"]
    model_name = Config["MODEL_NAME"]

    # 加载tokenizer配置
    tokenizer_config_path = Path(Config['MODEL_PATH']) / tokenizer_name / "config.json"
    model_config_path = Path(Config['MODEL_PATH']) / model_name / "config.json"

    try:
        with open(tokenizer_config_path, 'r') as f:
            tokenizer_config = json.load(f)
        with open(model_config_path, 'r') as f:
            model_config = json.load(f)

        logger.info(f"加载tokenizer配置: {tokenizer_name}")
        logger.info(f"加载模型配置: {model_name}")

        return tokenizer_config, model_config
    except Exception as e:
        logger.error(f"加载配置文件失败: {e}")
        raise


def load_model():
    """Loads the Kronos model and tokenizer with dynamic configuration."""
    logger.info(f"Loading Kronos model: {Config['MODEL_NAME']}...")

    # 动态加载配置
    tokenizer_config, model_config = load_model_configs()

    # 创建tokenizer和model实例
    tokenizer = KronosTokenizer(
        d_in=6,  # 固定输入维度 (OHLCVA)
        d_model=tokenizer_config['d_model'],
        n_heads=tokenizer_config['n_heads'],
        ff_dim=tokenizer_config['ff_dim'],
        n_enc_layers=tokenizer_config['n_enc_layers'],
        n_dec_layers=tokenizer_config['n_dec_layers'],
        ffn_dropout_p=tokenizer_config['ffn_dropout_p'],
        attn_dropout_p=tokenizer_config['attn_dropout_p'],
        resid_dropout_p=tokenizer_config['resid_dropout_p'],
        s1_bits=tokenizer_config['s1_bits'],
        s2_bits=tokenizer_config['s2_bits'],
        beta=tokenizer_config['beta'],
        gamma0=tokenizer_config['gamma0'],
        gamma=tokenizer_config['gamma'],
        zeta=tokenizer_config['zeta'],
        group_size=tokenizer_config['group_size']
    )

    model = Kronos(
        d_model=model_config['d_model'],
        n_heads=model_config['n_heads'],
        ff_dim=model_config['ff_dim'],
        n_layers=model_config['n_layers'],
        ffn_dropout_p=model_config['ffn_dropout_p'],
        attn_dropout_p=model_config['attn_dropout_p'],
        resid_dropout_p=model_config['resid_dropout_p'],
        s1_bits=model_config['s1_bits'],
        s2_bits=model_config['s2_bits'],
        token_dropout_p=model_config['token_dropout_p'],
        learn_te=model_config['learn_te']
    )

    # 加载预训练权重
    tokenizer_path = Path(Config['MODEL_PATH']) / Config['TOKENIZER_NAME']
    model_path = Path(Config['MODEL_PATH']) / Config['MODEL_NAME']

    from safetensors.torch import load_file
    tokenizer.load_state_dict(load_file(tokenizer_path / "model.safetensors"))
    model.load_state_dict(load_file(model_path / "model.safetensors"))

    tokenizer.eval()
    model.eval()

    # 创建预测器
    predictor = KronosPredictor(
        model,
        tokenizer,
        device=Config["DEVICE"],
        max_context=Config["MAX_CONTEXT"]
    )

    # 获取模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"模型加载成功: {Config['MODEL_NAME']}")
    logger.info(f"模型参数量: {total_params:,} ({total_params/1e6:.1f}M)")
    logger.info(f"推理设备: {Config['DEVICE']}")

    return predictor


def load_stock_data(stock_file_path):
    """Loads stock data from CSV file and prepares it for the model."""
    logger.info(f"Loading stock data from: {stock_file_path}")

    # Read CSV file
    df = pd.read_csv(stock_file_path)

    # Convert timestamps to datetime
    df['timestamps'] = pd.to_datetime(df['timestamps'])

    # Ensure the data has the required columns
    required_columns = ['timestamps', 'open', 'high', 'low', 'close', 'volume', 'amount']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    logger.info(f"Successfully loaded {len(df)} rows of stock data")
    logger.info(f"Date range: {df['timestamps'].min()} to {df['timestamps'].max()}")

    return df


def make_prediction(df, predictor):
    """Generates probabilistic forecasts using the Kronos model."""
    last_timestamp = df['timestamps'].max()

    # Calculate frequency from the data
    if len(df) > 1:
        time_diff = df['timestamps'].iloc[1] - df['timestamps'].iloc[0]
        freq = pd.Timedelta(hours=time_diff.total_seconds() / 3600)
    else:
        freq = pd.Timedelta(hours=1)  # Default to hourly

    start_new_range = last_timestamp + freq
    new_timestamps_index = pd.date_range(
        start=start_new_range,
        periods=Config["PRED_HORIZON"],
        freq=freq
    )
    y_timestamp = pd.Series(new_timestamps_index, name='y_timestamp')
    x_timestamp = df['timestamps']
    x_df = df[['open', 'high', 'low', 'close', 'volume', 'amount']]

    vol_temp_multiplier = Config["VOL_TEMP_MULTIPLIER"]

    with torch.no_grad():
        # 如果波动性温度倍数为1.0，则进行一次预测
        if vol_temp_multiplier == 1.0:
            logger.info(f"开始单次预测 (T={Config['TEMPERATURE']}, top_p={Config['TOP_P']}, samples={Config['N_PREDICTIONS']})...")
            begin_time = time.time()
            close_preds_main, volume_preds_main = predictor.predict(
                df=x_df, x_timestamp=x_timestamp, y_timestamp=y_timestamp,
                pred_len=Config["PRED_HORIZON"], T=Config["TEMPERATURE"],
                top_p=Config["TOP_P"], sample_count=Config["N_PREDICTIONS"],
                verbose=True
            )
            elapsed_time = time.time() - begin_time
            logger.info(f"单次预测完成，耗时: {elapsed_time:.2f}秒")

            # 波动性预测使用相同的结果
            close_preds_volatility = close_preds_main
            logger.info(f"使用相同预测结果进行波动性分析 (温度倍数={vol_temp_multiplier})")

        else:
            # 如果波动性温度倍数不为1.0，则进行两次预测
            vol_temperature = Config["TEMPERATURE"] * vol_temp_multiplier

            logger.info(f"开始主要预测 (T={Config['TEMPERATURE']}, top_p={Config['TOP_P']}, samples={Config['N_PREDICTIONS']})...")
            begin_time = time.time()
            close_preds_main, volume_preds_main = predictor.predict(
                df=x_df, x_timestamp=x_timestamp, y_timestamp=y_timestamp,
                pred_len=Config["PRED_HORIZON"], T=Config["TEMPERATURE"],
                top_p=Config["TOP_P"], sample_count=Config["N_PREDICTIONS"],
                verbose=True
            )
            elapsed_time = time.time() - begin_time
            logger.info(f"主要预测完成，耗时: {elapsed_time:.2f}秒")

            # 生成波动性预测 (使用配置的温度倍数)
            logger.info(f"开始波动性预测 (T={vol_temperature:.2f}, top_p={Config['TOP_P']}, 倍数={vol_temp_multiplier})...")
            begin_time = time.time()
            close_preds_volatility, _ = predictor.predict(
                df=x_df, x_timestamp=x_timestamp, y_timestamp=y_timestamp,
                pred_len=Config["PRED_HORIZON"], T=vol_temperature,
                top_p=Config["TOP_P"], sample_count=Config["N_PREDICTIONS"],
                verbose=True
            )
            elapsed_time = time.time() - begin_time
            logger.info(f"波动性预测完成，耗时: {elapsed_time:.2f}秒")

    return close_preds_main, volume_preds_main, close_preds_volatility


def calculate_metrics(hist_df, close_preds_df, v_close_preds_df):
    """
    Calculates upside and volatility amplification probabilities for the prediction horizon.
    """
    last_close = hist_df['close'].iloc[-1]

    # 1. Upside Probability (for the prediction horizon)
    final_preds = close_preds_df.iloc[-1]
    upside_prob = (final_preds > last_close).mean()

    # 2. Volatility Amplification Probability (over the prediction horizon)
    # 计算历史波动率 - 修复逻辑错误
    hist_log_returns = np.log(hist_df['close'] / hist_df['close'].shift(1)).dropna()

    # 修复: 确保有足够数据计算波动率
    # 对于5分钟数据，使用288个数据点（24小时）作为最小窗口
    vol_window = max(Config["VOL_WINDOW"], 288)  # 最少288个5分钟周期（24小时）
    if len(hist_log_returns) >= vol_window:
        historical_vol = hist_log_returns.iloc[-vol_window:].std() * np.sqrt(288)  # 24小时年化（288个5分钟）
    else:
        # 如果数据不足，使用所有可用数据
        historical_vol = hist_log_returns.std() * np.sqrt(288 * len(hist_log_returns) / len(hist_log_returns)) if len(hist_log_returns) > 1 else 0.001  # 默认小值

    logger.info(f"历史波动率 (24h): {historical_vol:.4f}")

    amplification_count = 0
    predicted_vols = []

    for col in v_close_preds_df.columns:
        # 构建完整的价格序列 (包括当前价格)
        full_sequence = pd.concat([pd.Series([last_close]), v_close_preds_df[col]]).reset_index(drop=True)
        # 计算对数收益率
        pred_log_returns = np.log(full_sequence / full_sequence.shift(1)).dropna()
        # 修复: 正确计算预测波动率并年化到24小时
        if len(pred_log_returns) > 1:
            predicted_vol = pred_log_returns.std() * np.sqrt(288)  # 统一年化到24小时（288个5分钟）
        else:
            predicted_vol = 0  # 防止单个数据点导致NaN
        predicted_vols.append(predicted_vol)

        if predicted_vol > historical_vol:
            amplification_count += 1

    vol_amp_prob = amplification_count / len(v_close_preds_df.columns)
    avg_predicted_vol = np.mean(predicted_vols)

    logger.info(f"平均预测波动率 (24h): {avg_predicted_vol:.4f}")
    logger.info(f"波动性放大概率: {vol_amp_prob:.2%}")
    logger.info(f"上涨概率 ({Config['PRED_HORIZON']} periods): {upside_prob:.2%}")

    return upside_prob, vol_amp_prob


def create_plot(hist_df, close_preds_df, volume_preds_df, stock_symbol):
    """Generates and saves a comprehensive forecast chart with actual data comparison."""
    logger.info("Generating comprehensive forecast chart with actual data comparison...")

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(15, 10), sharex=True,
        gridspec_kw={'height_ratios': [3, 1]}
    )

    hist_time = hist_df['timestamps']
    last_hist_time = hist_time.iloc[-1]

    # Calculate frequency from the data
    if len(hist_df) > 1:
        time_diff = hist_df['timestamps'].iloc[1] - hist_df['timestamps'].iloc[0]
        freq = pd.Timedelta(hours=time_diff.total_seconds() / 3600)
    else:
        freq = pd.Timedelta(hours=1)

    pred_time = pd.to_datetime([last_hist_time + freq * (i + 1) for i in range(len(close_preds_df))])

    # 尝试加载all目录的真实数据
    actual_data_loaded = False
    actual_data = None

    try:
        all_dir = Path("all")
        if all_dir.exists():
            all_files = list(all_dir.glob(f"*{stock_symbol}*.csv"))
            if all_files:
                all_file = all_files[0]
                actual_data = pd.read_csv(all_file)
                actual_data['timestamps'] = pd.to_datetime(actual_data['timestamps'])

                # 过滤出预测时间范围内的实际数据
                pred_start_time = pred_time[0]
                pred_end_time = pred_time[-1]
                actual_in_pred_range = actual_data[
                    (actual_data['timestamps'] >= pred_start_time) &
                    (actual_data['timestamps'] <= pred_end_time)
                ]

                if not actual_in_pred_range.empty:
                    actual_data_loaded = True
                    logger.info(f"成功加载 {len(actual_in_pred_range)} 个预测时间点的实际数据")
                else:
                    logger.info("预测时间范围内没有实际数据")
    except Exception as e:
        logger.warning(f"加载实际数据失败: {e}")

    # 价格图表
    ax1.plot(hist_time, hist_df['close'], color='royalblue', label='Historical Price', linewidth=1.5)
    mean_preds = close_preds_df.mean(axis=1)
    ax1.plot(pred_time, mean_preds, color='darkorange', linestyle='-', label='Mean Forecast', linewidth=2)
    ax1.fill_between(pred_time, close_preds_df.min(axis=1), close_preds_df.max(axis=1),
                     color='darkorange', alpha=0.2, label='Forecast Range (Min-Max)')

    # 如果有实际数据，添加实际数据折线
    if actual_data_loaded:
        ax1.plot(actual_in_pred_range['timestamps'], actual_in_pred_range['close'],
                color='green', linestyle='-', label='Actual Price', linewidth=2, marker='o', markersize=3)

        # 计算预测误差
        pred_errors = []
        for i, pred_t in enumerate(pred_time):
            actual_point = actual_in_pred_range[actual_in_pred_range['timestamps'] == pred_t]
            if not actual_point.empty:
                actual_price = actual_point['close'].iloc[0]
                pred_price = mean_preds.iloc[i]
                error = pred_price - actual_price
                pred_errors.append(error)

        if pred_errors:
            mean_error = np.mean(pred_errors)
            mean_abs_error = np.mean(np.abs(pred_errors))
            title_suffix = f" (MAE: {mean_abs_error:.2f})"
        else:
            title_suffix = ""
    else:
        title_suffix = ""

    ax1.set_title(f'{stock_symbol} Probabilistic Price Forecast vs Actual Data{title_suffix}',
                  fontsize=16, weight='bold')
    ax1.set_ylabel('Price')
    ax1.legend()
    ax1.grid(True, which='both', linestyle='--', linewidth=0.5)

    # 成交量图表
    ax2.bar(hist_time, hist_df['volume'], color='skyblue', label='Historical Volume',
            width=0.03 * (freq.total_seconds() / 3600))
    ax2.bar(pred_time, volume_preds_df.mean(axis=1), color='sandybrown',
            label='Mean Forecasted Volume', width=0.03 * (freq.total_seconds() / 3600))

    # 如果有实际数据，添加实际成交量
    if actual_data_loaded:
        ax2.bar(actual_in_pred_range['timestamps'], actual_in_pred_range['volume'],
                color='lightgreen', label='Actual Volume',
                width=0.03 * (freq.total_seconds() / 3600), alpha=0.7)

    ax2.set_ylabel('Volume')
    ax2.set_xlabel('Time')
    ax2.legend()
    ax2.grid(True, which='both', linestyle='--', linewidth=0.5)

    separator_time = hist_time.iloc[-1] + freq * 0.5
    for ax in [ax1, ax2]:
        ax.axvline(x=separator_time, color='red', linestyle='--', linewidth=1.5, label='_nolegend_')
        ax.tick_params(axis='x', rotation=30)

    fig.tight_layout()
    chart_path = Config["REPO_PATH"] / f'prediction_chart_{stock_symbol}.png'
    fig.savefig(chart_path, dpi=120)
    plt.close(fig)
    logger.info(f"Chart saved to: {chart_path}")


def save_raw_predictions(close_preds, volume_preds, v_close_preds, stock_symbol, timestamp_str):
    """保存模型的原始预测数据到CSV文件"""

    # 创建原始数据保存目录
    raw_data_dir = Path("predictions_raw")
    raw_data_dir.mkdir(exist_ok=True)

    # 按股票代码和日期创建子目录
    date_str = datetime.now(timezone.utc).strftime('%Y-%m-%d')
    symbol_dir = raw_data_dir / stock_symbol / date_str
    symbol_dir.mkdir(parents=True, exist_ok=True)

    # 文件名前缀
    file_prefix = f"{stock_symbol}_{timestamp_str}"

    logger.info(f"保存{stock_symbol}原始预测数据 ({close_preds.shape})...")

    # 保存为CSV格式
    close_preds.to_csv(symbol_dir / f"{file_prefix}_close_predictions.csv")
    volume_preds.to_csv(symbol_dir / f"{file_prefix}_volume_predictions.csv")
    v_close_preds.to_csv(symbol_dir / f"{file_prefix}_volatility_predictions.csv")

    # 保存数据描述信息
    metadata = {
        "symbol": stock_symbol,
        "timestamp": timestamp_str,
        "shape": {
            "periods": close_preds.shape[0],
            "samples": close_preds.shape[1]
        },
        "config": {
            "temperature": Config["TEMPERATURE"],
            "top_p": Config["TOP_P"],
            "num_samples": Config["N_PREDICTIONS"],
            "forecast_horizon": Config["PRED_HORIZON"]
        }
    }

    with open(symbol_dir / f"{file_prefix}_metadata.json", 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logger.info(f"原始预测数据已保存: {symbol_dir}")

    return {
        "symbol_dir": str(symbol_dir),
        "files_saved": 4
    }


def compare_with_all_data(close_preds, stock_symbol, timestamp_str, last_hist_timestamp):
    """
    将预测结果与all目录下的历史数据进行对比分析

    Args:
        close_preds: 预测数据DataFrame
        stock_symbol: 股票代码
        timestamp_str: 当前时间戳字符串（用于文件名）
        last_hist_timestamp: 历史数据的最后时间戳
    """
    logger.info(f"开始对比 {stock_symbol} 的预测结果与all目录数据...")

    # 检查all目录是否存在
    all_dir = Path("all")
    if not all_dir.exists():
        logger.warning("all目录不存在，跳过对比分析")
        return None

    # 查找对应的all数据文件
    all_files = list(all_dir.glob(f"*{stock_symbol}*.csv"))
    if not all_files:
        logger.warning(f"未找到 {stock_symbol} 对应的all数据文件，跳过对比分析")
        return None

    all_file = all_files[0]
    logger.info(f"找到all数据文件: {all_file.name}")

    try:
        # 加载all目录数据
        all_data = pd.read_csv(all_file)
        all_data['timestamps'] = pd.to_datetime(all_data['timestamps'])

        # 获取预测的时间范围
        pred_horizon = Config["PRED_HORIZON"]

        # 计算预测的时间点（假设5分钟间隔）
        pred_timestamps = pd.date_range(
            start=last_hist_timestamp + pd.Timedelta(minutes=5),
            periods=pred_horizon,
            freq='5min'
        )

        # 在all数据中查找对应的实际数据
        comparison_results = []
        accuracy_metrics = {}

        for i, pred_timestamp in enumerate(pred_timestamps):
            # 在all数据中查找对应时间点的实际数据
            actual_data = all_data[all_data['timestamps'] == pred_timestamp]

            if not actual_data.empty:
                actual_close = actual_data['close'].iloc[0]
                # 获取预测的统计信息
                pred_samples = close_preds.iloc[i]
                pred_mean = pred_samples.mean()
                pred_std = pred_samples.std()
                pred_median = pred_samples.median()

                # 计算误差
                error = pred_mean - actual_close
                error_percent = (error / actual_close) * 100

                comparison_results.append({
                    'timestamp': pred_timestamp,
                    'actual_close': actual_close,
                    'pred_mean': pred_mean,
                    'pred_median': pred_median,
                    'pred_std': pred_std,
                    'error': error,
                    'error_percent': error_percent,
                    'within_1std': abs(error) <= pred_std,
                    'within_2std': abs(error) <= 2 * pred_std
                })

        if comparison_results:
            # 转换为DataFrame
            comparison_df = pd.DataFrame(comparison_results)

            # 计算总体指标
            accuracy_metrics = {
                'num_comparisons': len(comparison_df),
                'mean_absolute_error': comparison_df['error'].abs().mean(),
                'mean_absolute_percentage_error': comparison_df['error_percent'].abs().mean(),
                'within_1std_rate': comparison_df['within_1std'].mean(),
                'within_2std_rate': comparison_df['within_2std'].mean(),
                'accuracy_rate': (comparison_df['error_percent'].abs() <= 5).mean(),  # 5%以内算准确
                'best_prediction': comparison_df.loc[comparison_df['error_percent'].abs().idxmin()].to_dict(),
                'worst_prediction': comparison_df.loc[comparison_df['error_percent'].abs().idxmax()].to_dict()
            }

            # 保存对比结果
            comparison_dir = Path("predictions_raw") / stock_symbol / datetime.now(timezone.utc).strftime('%Y-%m-%d')
            comparison_dir.mkdir(parents=True, exist_ok=True)

            comparison_df.to_csv(comparison_dir / f"{stock_symbol}_{timestamp_str}_comparison.csv", index=False)

            # 保存指标
            with open(comparison_dir / f"{stock_symbol}_{timestamp_str}_metrics.json", 'w', encoding='utf-8') as f:
                json.dump(accuracy_metrics, f, indent=2, ensure_ascii=False, default=str)

            # 输出对比结果
            logger.info(f"对比分析完成: {len(comparison_df)} 个时间点对比")
            logger.info(f"平均绝对误差: {accuracy_metrics['mean_absolute_error']:.2f}")
            logger.info(f"平均绝对百分比误差: {accuracy_metrics['mean_absolute_percentage_error']:.2f}%")
            logger.info(f"1倍标准差内准确率: {accuracy_metrics['within_1std_rate']:.1%}")
            logger.info(f"2倍标准差内准确率: {accuracy_metrics['within_2std_rate']:.1%}")
            logger.info(f"5%误差内准确率: {accuracy_metrics['accuracy_rate']:.1%}")

            return accuracy_metrics
        else:
            logger.warning("未找到匹配的时间点进行对比")

            # 尝试进行历史数据回溯对比
            logger.info("尝试进行历史数据回溯对比...")
            historical_comparison = compare_with_historical_data(close_preds, all_data, stock_symbol, timestamp_str)
            return historical_comparison

    except Exception as e:
        logger.error(f"对比分析失败: {e}")
        return None


def compare_with_historical_data(close_preds, all_data, stock_symbol, timestamp_str):
    """
    使用历史数据进行回溯对比分析
    """
    try:
        # 获取all数据的最后时间点
        last_all_timestamp = all_data['timestamps'].max()
        logger.info(f"all数据最后时间点: {last_all_timestamp}")

        # 如果预测时间点超出all数据范围，使用历史数据进行模拟对比
        # 从all数据中随机选择一段历史数据作为"预测目标"
        comparison_results = []

        # 选择历史数据中与预测长度相同的连续时间段
        pred_length = len(close_preds)
        if len(all_data) > pred_length:
            # 随机选择一个起始点（避免使用最近的数据）
            start_idx = np.random.randint(0, len(all_data) - pred_length - 1)
            historical_segment = all_data.iloc[start_idx:start_idx + pred_length].copy()

            logger.info(f"使用历史数据段进行模拟对比: {historical_segment['timestamps'].iloc[0]} 到 {historical_segment['timestamps'].iloc[-1]}")

            for i in range(pred_length):
                actual_close = historical_segment['close'].iloc[i]
                pred_samples = close_preds.iloc[i]
                pred_mean = pred_samples.mean()
                pred_std = pred_samples.std()
                pred_median = pred_samples.median()

                # 计算误差
                error = pred_mean - actual_close
                error_percent = (error / actual_close) * 100

                comparison_results.append({
                    'timestamp': historical_segment['timestamps'].iloc[i],
                    'actual_close': actual_close,
                    'pred_mean': pred_mean,
                    'pred_median': pred_median,
                    'pred_std': pred_std,
                    'error': error,
                    'error_percent': error_percent,
                    'within_1std': abs(error) <= pred_std,
                    'within_2std': abs(error) <= 2 * pred_std,
                    'is_historical_simulation': True
                })

            # 转换为DataFrame
            comparison_df = pd.DataFrame(comparison_results)

            # 计算总体指标
            accuracy_metrics = {
                'num_comparisons': len(comparison_df),
                'mean_absolute_error': comparison_df['error'].abs().mean(),
                'mean_absolute_percentage_error': comparison_df['error_percent'].abs().mean(),
                'within_1std_rate': comparison_df['within_1std'].mean(),
                'within_2std_rate': comparison_df['within_2std'].mean(),
                'accuracy_rate': (comparison_df['error_percent'].abs() <= 5).mean(),
                'best_prediction': comparison_df.loc[comparison_df['error_percent'].abs().idxmin()].to_dict(),
                'worst_prediction': comparison_df.loc[comparison_df['error_percent'].abs().idxmax()].to_dict(),
                'is_historical_simulation': True,
                'historical_segment_range': {
                    'start': str(historical_segment['timestamps'].iloc[0]),
                    'end': str(historical_segment['timestamps'].iloc[-1])
                }
            }

            # 保存对比结果
            comparison_dir = Path("predictions_raw") / stock_symbol / datetime.now(timezone.utc).strftime('%Y-%m-%d')
            comparison_dir.mkdir(parents=True, exist_ok=True)

            comparison_df.to_csv(comparison_dir / f"{stock_symbol}_{timestamp_str}_historical_comparison.csv", index=False)

            # 保存指标
            with open(comparison_dir / f"{stock_symbol}_{timestamp_str}_historical_metrics.json", 'w', encoding='utf-8') as f:
                json.dump(accuracy_metrics, f, indent=2, ensure_ascii=False, default=str)

            # 输出对比结果
            logger.info(f"历史数据模拟对比完成: {len(comparison_df)} 个时间点对比")
            logger.info(f"历史数据段: {accuracy_metrics['historical_segment_range']['start']} 到 {accuracy_metrics['historical_segment_range']['end']}")
            logger.info(f"平均绝对误差: {accuracy_metrics['mean_absolute_error']:.2f}")
            logger.info(f"平均绝对百分比误差: {accuracy_metrics['mean_absolute_percentage_error']:.2f}%")
            logger.info(f"1倍标准差内准确率: {accuracy_metrics['within_1std_rate']:.1%}")
            logger.info(f"2倍标准差内准确率: {accuracy_metrics['within_2std_rate']:.1%}")
            logger.info(f"5%误差内准确率: {accuracy_metrics['accuracy_rate']:.1%}")

            return accuracy_metrics
        else:
            logger.warning("历史数据不足，无法进行模拟对比")
            return None

    except Exception as e:
        logger.error(f"历史数据对比分析失败: {e}")
        return None


def main_task(model):
    """Executes one full update cycle."""
    logger.info("=" * 60)
    logger.info(f"Starting update task at {datetime.now(timezone.utc)}")
    logger.info("=" * 60)

    # Find all stock data files
    data_path = Path(Config["DATA_PATH"])
    stock_files = list(data_path.glob("stock_*.csv"))

    if not stock_files:
        logger.error("No stock data files found in the data directory!")
        return

    logger.info(f"Found {len(stock_files)} stock data files:")
    for file in stock_files:
        logger.info(f"  - {file.name}")

    # Process each stock file
    for stock_file in stock_files:
        try:
            logger.info(f"\n{'='*50}")
            logger.info(f"Processing: {stock_file.name}")
            logger.info(f"{'='*50}")

            # Extract stock symbol from filename
            stock_symbol = stock_file.stem.split('_')[1]

            # Load stock data
            df = load_stock_data(stock_file)

            # Use recent data for prediction
            df_for_model = df.tail(Config["HIST_POINTS"])

            # Make prediction
            close_preds, volume_preds, v_close_preds = make_prediction(df_for_model, model)

            # Calculate metrics
            hist_df_for_metrics = df_for_model.tail(Config["VOL_WINDOW"])
            upside_prob, vol_amp_prob = calculate_metrics(hist_df_for_metrics, close_preds, v_close_preds)

            # Create plot
            hist_df_for_plot = df_for_model.tail(min(Config["HIST_POINTS"], len(df_for_model)))
            create_plot(hist_df_for_plot, close_preds, volume_preds, stock_symbol)

            # Save raw predictions
            timestamp_str = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
            save_info = save_raw_predictions(close_preds, volume_preds, v_close_preds, stock_symbol, timestamp_str)
            logger.info(f"{stock_symbol} 原始数据保存完成: {save_info['files_saved']} 个文件")

            # Compare with all directory data
            # 获取历史数据的最后时间戳
            last_hist_timestamp = df_for_model['timestamps'].max()
            comparison_metrics = compare_with_all_data(close_preds, stock_symbol, timestamp_str, last_hist_timestamp)
            if comparison_metrics:
                logger.info(f"{stock_symbol} 对比分析完成，详细指标已保存")
            else:
                logger.info(f"{stock_symbol} 对比分析跳过或未找到匹配数据")

            # Memory cleanup
            del df, df_for_model, close_preds, volume_preds, v_close_preds
            del hist_df_for_metrics, hist_df_for_plot
            gc.collect()

            logger.info(f"Successfully processed {stock_file.name}")

        except Exception as e:
            logger.error(f"Error processing {stock_file.name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    logger.info("\n" + "=" * 60)
    logger.info("All stock predictions completed!")
    logger.info("=" * 60)


def main():
    """Main function to run the prediction pipeline."""
    logger.info("=" * 60)
    logger.info(f"Starting Kronos Stock Prediction at {datetime.now(timezone.utc)}")
    logger.info("=" * 60)

    # Ensure model directory exists
    model_path = Path(Config["MODEL_PATH"])
    model_path.mkdir(parents=True, exist_ok=True)

    # Load model
    predictor = load_model()

    # Run main task
    main_task(predictor)


if __name__ == '__main__':
    main()