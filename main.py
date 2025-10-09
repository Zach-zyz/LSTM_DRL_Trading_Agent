import os
import config
from data.data_fetcher import DataFetcher
from data.indicators import TechnicalIndicators, process_csv_file
from data.visualization import ChartVisualizer
from typing import Optional, Tuple, Dict
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv

load_dotenv()


def main():
    # 从环境变量获取API key
    api_key = os.getenv('TWELVE_DATA_API_KEY')

    # 初始化数据获取器
    fetcher = DataFetcher(api_key = api_key)

    data = None

    source_config = {
        "source": "twelvedata",
        "symbol": config.TWELVEDATA_DATA_CONFIG["symbol"],
        "interval": config.TWELVEDATA_DATA_CONFIG["interval"],
        "outputsize": config.TWELVEDATA_DATA_CONFIG["outputsize"],
        "start_date": config.TWELVEDATA_DATA_CONFIG["start_date"],
        "end_date": config.TWELVEDATA_DATA_CONFIG["end_date"]
    }

    data = fetcher.fetch_data(**source_config) # already validated and cleaned

    if data is not None and not data.empty:
        print("数据获取成功!")
        # 显示数据信息
        print(f"\n数据概览:")
        print(f"记录数量: {len(data)}")
        print(f"时间范围: {data['timestamp'].min()} 到 {data['timestamp'].max()}")
        print(f"价格统计:")
        print(f"  开盘价范围: {data['open'].min():.2f} - {data['open'].max():.2f}")
        print(f"  收盘价均值: {data['close'].mean():.2f}")
        if 'volume' in data.columns:
            print(f"  成交量均值: {data['volume'].mean():.0f}")
        else:
            print(f"  成交量: 无数据（外汇对不提供成交量）")
        print(f"数据前5行:")
        print(data.head())
        
        # 保存数据
        filepath = fetcher.save_data(data)
    else:
        print("\n数据获取失败，请检查:")
        print("1. 是否设置了 TWELVE_DATA_API_KEY 环境变量")
        print("2. API key 是否有效")
        print("3. 网络连接是否正常")
        return None


    # 初始化技术指标计算器
    run_indicators = input("是否运行技术指标计算器? (y/n): ")
    if run_indicators == "y":
        # 检查文件是否存在
        if not os.path.exists(filepath):
            print(f"错误: 找不到数据文件 {filepath}")
            print("请先运行 data_fetcher. py 获取数据")
            return None
        
        # 处理数据
        print("=" * 60)
        print(f"{config.TWELVEDATA_DATA_CONFIG['symbol']} 技术指标计算")
        print("=" * 60)
        
        result_df = process_csv_file(
        input_path=filepath,
        ema_periods=config.INDICATORS_CONFIG["ema_periods"],  
        rsi_period=config.INDICATORS_CONFIG["rsi_period"]   
        )
        
        



if __name__ == "__main__":
    main()