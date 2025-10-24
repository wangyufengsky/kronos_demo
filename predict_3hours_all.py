#!/usr/bin/env python3
"""
三小时股票预测脚本 - 针对all目录下的股票数据
使用Kronos模型对all目录下的股票CSV文件进行三小时（36个5分钟周期）预测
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


# --- Configuration for 3-hour prediction ---
Config = {
    # 路径配置
    "REPO_PATH": Path(__file__).parent.resolve(),  # 项目根目录路径
    "MODEL_PATH": "../Kronos_model",              # Kronos模型文件存放路径
    "DATA_PATH": "all",                           # 股票数据CSV文件存放目录
    "RESULT_PATH": "result",                       # 预测结果保存目录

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

    # 数据窗口配置 - 针对三小时预测
    "HIST_POINTS": 360,                           # 历史数据点数（用于模型输入）
    "PRED_HORIZON": 36,                           # 预测周期数：36个5分钟周期 = 3小时
    "VOL_WINDOW": 48,                             # 波动率计算窗口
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
        freq = pd.Timedelta(minutes=5)  # 固定为5分钟间隔
    else:
        freq = pd.Timedelta(minutes=5)  # 默认5分钟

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
            logger.info(f"开始三小时预测 (T={Config['TEMPERATURE']}, top_p={Config['TOP_P']}, samples={Config['N_PREDICTIONS']})...")
            begin_time = time.time()
            close_preds_main, volume_preds_main = predictor.predict(
                df=x_df, x_timestamp=x_timestamp, y_timestamp=y_timestamp,
                pred_len=Config["PRED_HORIZON"], T=Config["TEMPERATURE"],
                top_p=Config["TOP_P"], sample_count=Config["N_PREDICTIONS"],
                verbose=True
            )
            elapsed_time = time.time() - begin_time
            logger.info(f"三小时预测完成，耗时: {elapsed_time:.2f}秒")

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
    # 计算历史波动率
    hist_log_returns = np.log(hist_df['close'] / hist_df['close'].shift(1)).dropna()

    # 使用288个数据点（24小时）作为最小窗口
    vol_window = max(Config["VOL_WINDOW"], 288)  # 最少288个5分钟周期（24小时）
    if len(hist_log_returns) >= vol_window:
        historical_vol = hist_log_returns.iloc[-vol_window:].std() * np.sqrt(288)  # 24小时年化
    else:
        # 如果数据不足，使用所有可用数据
        historical_vol = hist_log_returns.std() * np.sqrt(288 * len(hist_log_returns) / len(hist_log_returns)) if len(hist_log_returns) > 1 else 0.001

    logger.info(f"历史波动率 (24h): {historical_vol:.4f}")

    amplification_count = 0
    predicted_vols = []

    for col in v_close_preds_df.columns:
        # 构建完整的价格序列 (包括当前价格)
        full_sequence = pd.concat([pd.Series([last_close]), v_close_preds_df[col]]).reset_index(drop=True)
        # 计算对数收益率
        pred_log_returns = np.log(full_sequence / full_sequence.shift(1)).dropna()
        # 计算预测波动率并年化到24小时
        if len(pred_log_returns) > 1:
            predicted_vol = pred_log_returns.std() * np.sqrt(288)  # 统一年化到24小时
        else:
            predicted_vol = 0
        predicted_vols.append(predicted_vol)

        if predicted_vol > historical_vol:
            amplification_count += 1

    vol_amp_prob = amplification_count / len(v_close_preds_df.columns)
    avg_predicted_vol = np.mean(predicted_vols)

    logger.info(f"平均预测波动率 (24h): {avg_predicted_vol:.4f}")
    logger.info(f"波动性放大概率: {vol_amp_prob:.2%}")
    logger.info(f"上涨概率 ({Config['PRED_HORIZON']} periods): {upside_prob:.2%}")

    return upside_prob, vol_amp_prob


def save_prediction_results(close_preds, volume_preds, stock_symbol, timestamp_str):
    """保存预测结果到result目录"""

    # 确保result目录存在
    result_dir = Path(Config["RESULT_PATH"])
    result_dir.mkdir(exist_ok=True)

    # 按股票代码创建子目录
    symbol_dir = result_dir / stock_symbol
    symbol_dir.mkdir(exist_ok=True)

    # 文件名前缀
    file_prefix = f"{stock_symbol}_3hour_prediction_{timestamp_str}"

    logger.info(f"保存{stock_symbol}三小时预测结果到result目录...")

    # 保存价格预测结果
    close_preds.to_csv(symbol_dir / f"{file_prefix}_close.csv")

    # 保存成交量预测结果
    volume_preds.to_csv(symbol_dir / f"{file_prefix}_volume.csv")

    # 计算并保存预测统计信息
    # 转换时间戳为字符串格式
    close_mean_dict = {str(k): v for k, v in close_preds.mean(axis=1).to_dict().items()}
    close_std_dict = {str(k): v for k, v in close_preds.std(axis=1).to_dict().items()}
    volume_mean_dict = {str(k): v for k, v in volume_preds.mean(axis=1).to_dict().items()}
    volume_std_dict = {str(k): v for k, v in volume_preds.std(axis=1).to_dict().items()}

    prediction_stats = {
        "symbol": stock_symbol,
        "prediction_time": timestamp_str,
        "prediction_horizon": "3小时",
        "prediction_periods": Config["PRED_HORIZON"],
        "config": {
            "temperature": Config["TEMPERATURE"],
            "top_p": Config["TOP_P"],
            "num_samples": Config["N_PREDICTIONS"],
            "forecast_horizon": Config["PRED_HORIZON"]
        },
        "statistics": {
            "close_mean": close_mean_dict,
            "close_std": close_std_dict,
            "volume_mean": volume_mean_dict,
            "volume_std": volume_std_dict
        }
    }

    with open(symbol_dir / f"{file_prefix}_stats.json", 'w', encoding='utf-8') as f:
        json.dump(prediction_stats, f, indent=2, ensure_ascii=False)

    logger.info(f"三小时预测结果已保存: {symbol_dir}")

    return {
        "symbol_dir": str(symbol_dir),
        "files_saved": 3
    }


def create_summary_report(stock_files, results):
    """创建预测汇总报告"""

    summary_dir = Path(Config["RESULT_PATH"]) / "summary"
    summary_dir.mkdir(exist_ok=True)

    timestamp_str = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')

    summary_data = {
        "prediction_time": timestamp_str,
        "total_stocks": len(stock_files),
        "processed_stocks": len(results),
        "prediction_horizon": "3小时",
        "results": results
    }

    with open(summary_dir / f"prediction_summary_{timestamp_str}.json", 'w', encoding='utf-8') as f:
        json.dump(summary_data, f, indent=2, ensure_ascii=False)

    logger.info(f"预测汇总报告已保存: {summary_dir}")


def main_task(model):
    """Executes one full update cycle for all stocks."""
    logger.info("=" * 60)
    logger.info(f"Starting 3-hour prediction task at {datetime.now(timezone.utc)}")
    logger.info("=" * 60)

    # Find all stock data files in all directory
    data_path = Path(Config["DATA_PATH"])
    stock_files = list(data_path.glob("stock_*.csv"))

    if not stock_files:
        logger.error("No stock data files found in the all directory!")
        return

    logger.info(f"Found {len(stock_files)} stock data files:")
    for file in stock_files:
        logger.info(f"  - {file.name}")

    results = []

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

            # Save prediction results
            timestamp_str = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
            save_info = save_prediction_results(close_preds, volume_preds, stock_symbol, timestamp_str)

            # 记录结果
            result_info = {
                "symbol": stock_symbol,
                "file": stock_file.name,
                "upside_probability": upside_prob,
                "volatility_amplification_probability": vol_amp_prob,
                "save_info": save_info,
                "status": "success"
            }
            results.append(result_info)

            logger.info(f"Successfully processed {stock_file.name}")
            logger.info(f"上涨概率: {upside_prob:.2%}")
            logger.info(f"波动性放大概率: {vol_amp_prob:.2%}")

            # Memory cleanup
            del df, df_for_model, close_preds, volume_preds, v_close_preds
            del hist_df_for_metrics
            gc.collect()

        except Exception as e:
            logger.error(f"Error processing {stock_file.name}: {e}")
            import traceback
            traceback.print_exc()

            # 记录失败结果
            results.append({
                "symbol": stock_file.stem.split('_')[1] if '_' in stock_file.stem else stock_file.stem,
                "file": stock_file.name,
                "status": "failed",
                "error": str(e)
            })
            continue

    # 创建汇总报告
    create_summary_report(stock_files, results)

    logger.info("\n" + "=" * 60)
    logger.info("All 3-hour stock predictions completed!")
    logger.info("=" * 60)


def main():
    """Main function to run the 3-hour prediction pipeline."""
    logger.info("=" * 60)
    logger.info(f"Starting Kronos 3-Hour Stock Prediction at {datetime.now(timezone.utc)}")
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