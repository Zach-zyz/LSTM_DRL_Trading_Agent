"""
XAUUSD数据获取模块
支持多种数据源获取XAUUSD（黄金兑美元）5分钟K线数据
"""

import pandas as pd
import numpy as np
from twelvedata import TDClient
from datetime import datetime, timedelta
import warnings
import os
from typing import Optional, Tuple, Dict
from dotenv import load_dotenv
from config import TWELVEDATA_DATA_CONFIG

# 加载 .env 文件中的环境变量
load_dotenv()

warnings.filterwarnings('ignore')

class DataFetcher:
    """数据获取器"""

    def __init__(self, api_key: Optional[str] = None):
        """
        初始化数据获取器

        Args:
            api_key: Twelve Data API key，如果不提供则从环境变量 TWELVE_DATA_API_KEY 读取
        """
        self.data_dir = os.path.dirname(os.path.abspath(__file__))

        # Get API key from environment variable
        self.api_key = api_key 

        if self.api_key:
            self.td_client = TDClient(apikey=self.api_key)
        else:
            self.td_client = None
            print("警告: 未设置 Twelve Data API key，请通过构造函数传入或设置环境变量 TWELVE_DATA_API_KEY")
        
    def fetch_twelvedata_data(self,
                             symbol: str = TWELVEDATA_DATA_CONFIG["symbol"],  # 黄金兑美元
                             interval: str = TWELVEDATA_DATA_CONFIG["interval"],   # 5分钟间隔
                             outputsize: int = TWELVEDATA_DATA_CONFIG["outputsize"],   # 输出数据点数
                             start_date: Optional[str] = TWELVEDATA_DATA_CONFIG["start_date"],  # 开始日期 YYYY-MM-DD
                             end_date: Optional[str] = TWELVEDATA_DATA_CONFIG["end_date"]     # 结束日期 YYYY-MM-DD
                             ) -> Optional[pd.DataFrame]:
        """
        使用 Twelve Data API 获取黄金数据

        Args:
            symbol: 交易符号，XAU/USD 为黄金兑美元
            interval: 时间间隔 (1min, 5min, 15min, 30min, 45min, 1h, 2h, 4h, 1day, 1week, 1month)
            outputsize: 返回数据点数量（最多5000），与日期参数互斥
            start_date: 开始日期 (格式: YYYY-MM-DD)
            end_date: 结束日期 (格式: YYYY-MM-DD)

        Returns:
            DataFrame包含OHLCV数据
        """
        try:
            if not self.td_client:
                print("错误: Twelve Data 客户端未初始化，请设置 API key")
                return None

            print(f"正在使用 Twelve Data 获取 {symbol} 数据...")

            # 构建请求参数
            params = {
                "symbol": symbol,
                "interval": interval,
            }

            # 如果指定了日期范围，使用日期参数；否则使用 outputsize
            if start_date and end_date:
                params["start_date"] = start_date
                params["end_date"] = end_date
                print(f"时间范围: {start_date} 到 {end_date}")
            else:
                params["outputsize"] = outputsize
                print(f"获取最近 {outputsize} 条数据")

            # 获取时间序列数据
            ts = self.td_client.time_series(**params)

            # 转换为 pandas DataFrame
            data = ts.as_pandas()

            if data is None or data.empty:
                print(f"警告: Twelve Data 获取到空数据 {symbol}")
                return None

            # 重置索引，将时间作为列
            data.reset_index(inplace=True)
            data.rename(columns={'datetime': 'timestamp'}, inplace=True)

            # 确保列名小写
            data.columns = data.columns.str.lower()

            # 只保留OHLCV列
            data = data[['timestamp', 'open', 'high', 'low', 'close']].copy()

            # 转换数据类型
            data['timestamp'] = pd.to_datetime(data['timestamp'])
            for col in ['open', 'high', 'low', 'close']:
                data[col] = pd.to_numeric(data[col], errors='coerce')

            # 按时间排序（从旧到新）
            data = data.sort_values('timestamp').reset_index(drop=True)

            print(f"成功获取 {len(data)} 条记录，时间范围: {data['timestamp'].min()} 到 {data['timestamp'].max()}")

            return data

        except Exception as e:
            print(f"Twelve Data 获取数据失败: {e}")
            return None
    
    
    def fetch_manual_data(self, csv_path: str) -> Optional[pd.DataFrame]:
        """
        从本地CSV文件加载数据
        
        Args:
            csv_path: CSV文件路径
            
        Returns:
            DataFrame包含OHLCV数据
        """
        try:
            print(f"正在从本地文件加载数据: {csv_path}")
            
            if not os.path.exists(csv_path):
                print(f"文件不存在: {csv_path}")
                return None
            
            data = pd.read_csv(csv_path)
            
            # 检查必要的列
            required_columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
            missing_columns = [col for col in required_columns if col not in data.columns]
            
            if missing_columns:
                print(f"CSV文件缺少必要的列: {missing_columns}")
                return None
            
            # 转换时间格式
            data['timestamp'] = pd.to_datetime(data['timestamp'])
            
            print(f"成功加载 {len(data)} 条记录")
            
            return data
            
        except Exception as e:
            print(f"加载本地数据失败: {e}")
            return None
    
    def fetch_data(self,
                   source: str = "twelvedata",
                   **kwargs) -> Optional[pd.DataFrame]:
        """
        统一的数据获取接口

        Args:
            source: 数据源 ("twelvedata", "manual")
            **kwargs: 各数据源的特定参数

        Returns:
            DataFrame包含OHLCV数据
        """
        data = None

        if source == "twelvedata":
            data = self.fetch_twelvedata_data(**kwargs)
        elif source == "manual":
            data = self.fetch_manual_data(**kwargs)
        else:
            print(f"不支持的数据源: {source}")
            return None

        if data is not None:
            # 基本数据验证
            data = self._validate_data(data)

        return data
    
    def _validate_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        验证和清理数据
        
        Args:
            data: 原始数据
            
        Returns:
            清理后的数据
        """
        print("正在验证数据质量...")
        
        # 检查数据完整性
        initial_count = len(data)
        
        # 去除空值
        data = data.dropna()
        
        # 确保价格为正数
        price_columns = ['open', 'high', 'low', 'close']
        for col in price_columns:
            data = data[data[col] > 0]
        
        # 确保高价 >= 低价
        data = data[data['high'] >= data['low']]
        
        # 确保开盘价和收盘价在合理范围内
        data = data[(data['open'] >= data['low']) & (data['open'] <= data['high'])]
        data = data[(data['close'] >= data['low']) & (data['close'] <= data['high'])]
        
        # 排序
        data = data.sort_values('timestamp').reset_index(drop=True)
        
        final_count = len(data)
        
        print(f"数据验证完成: {initial_count} -> {final_count} 条记录")
        
        if final_count == 0:
            print("警告: 验证后没有有效数据")
            
        return data
    
    def save_data(self, data: pd.DataFrame, filename: Optional[str] = None) -> str:
        """
        保存数据到CSV文件

        Args:
            data: 要保存的数据
            filename: 文件名（可选），如果不提供则自动根据时间戳范围生成

        Returns:
            保存的文件路径
        """
        # 如果未提供文件名，根据时间戳范围自动生成
        if filename is None:
            if 'timestamp' in data.columns and len(data) > 0:
                start_date = data['timestamp'].min().strftime('%Y%m%d')
                end_date = data['timestamp'].max().strftime('%Y%m%d')
                filename = f"{TWELVEDATA_DATA_CONFIG['symbol']}_{TWELVEDATA_DATA_CONFIG['interval']}_{start_date}_{end_date}.csv"
            else:
                filename = f"{TWELVEDATA_DATA_CONFIG['symbol']}_{TWELVEDATA_DATA_CONFIG['interval']}.csv"

        filepath = os.path.join(self.data_dir, filename)

        try:
            data.to_csv(filepath, index=False)
            print(f"数据已保存到: {filepath}")
            return filepath
        except Exception as e:
            print(f"保存数据失败: {e}")
            return ""
    

def main():
    """主函数示例"""
    # 从环境变量或参数获取API key
    # 也可以直接传入: fetcher = XAUUSDDataFetcher(api_key="your_api_key_here")
    fetcher = DataFetcher()

    # 尝试多个数据源配置
    # Twelve Data API 参数说明:
    # - symbol: XAU/USD (黄金兑美元)
    # - interval: 时间间隔 (1min, 5min, 15min, 30min, 1h, 1day等)
    # - outputsize: 返回数据点数量，最多5000
    data_sources = [
        {"source": "twelvedata", "symbol": "XAU/USD", "interval": "5min", "outputsize": 5000},
        {"source": "twelvedata", "symbol": "XAU/USD", "interval": "5min", "outputsize": 500},
        {"source": "twelvedata", "symbol": "XAU/USD", "interval": "15min", "outputsize": 500},
        {"source": "twelvedata", "symbol": "XAU/USD", "interval": "1h", "outputsize": 500},
    ]

    data = None

    for source_config in data_sources:
        print(f"\n尝试数据源配置: {source_config}")
        data = fetcher.fetch_data(**source_config)
        if data is not None and not data.empty:
            print("数据获取成功!")
            break
        else:
            print("数据获取失败，尝试下一个数据源...")

    if data is not None and not data.empty:
        print("\n使用 Twelve Data 获取的数据")
    else:
        print("\n所有数据源都失败，请检查:")
        print("1. 是否设置了 TWELVE_DATA_API_KEY 环境变量")
        print("2. API key 是否有效")
        print("3. 网络连接是否正常")
        return None, None
     
    if data is not None and not data.empty:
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
        
        return data, filepath
    else:
        print("数据获取完全失败")
        return None, None

if __name__ == "__main__":
    data, filepath = main()