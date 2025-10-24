#!/usr/bin/env python3
"""
快速测试脚本 - 使用较少的样本进行预测测试
"""

import os
import logging
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

from predict_3hours_all import load_model, load_stock_data, make_prediction, save_prediction_results

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def test_quick_prediction():
    """快速测试预测功能"""
    logger.info("Starting quick prediction test...")

    try:
        # 加载模型
        predictor = load_model()

        # 加载股票数据
        stock_file = Path("all/stock_002049_5_2025_all.csv")
        df = load_stock_data(stock_file)

        # 使用最近的数据
        df_for_model = df.tail(360)  # 30小时历史数据

        # 修改配置以减少样本数量
        from predict_3hours_all import Config
        original_samples = Config["N_PREDICTIONS"]
        Config["N_PREDICTIONS"] = 5  # 减少到5个样本

        logger.info("开始快速预测 (5个样本)...")

        # 进行预测
        close_preds, volume_preds, _ = make_prediction(df_for_model, predictor)

        # 恢复原始配置
        Config["N_PREDICTIONS"] = original_samples

        # 保存结果
        timestamp_str = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
        save_info = save_prediction_results(close_preds, volume_preds, "002049", timestamp_str)

        logger.info(f"快速测试完成！结果保存到: {save_info['symbol_dir']}")

        # 显示预测统计
        logger.info(f"预测时间点: {len(close_preds)} 个")
        logger.info(f"预测样本数: {len(close_preds.columns)} 个")
        logger.info(f"预测价格范围: {close_preds.min().min():.2f} - {close_preds.max().max():.2f}")

        return True

    except Exception as e:
        logger.error(f"快速测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == '__main__':
    test_quick_prediction()