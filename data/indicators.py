"""
技术指标计算模块
基于本地XAUUSD数据计算技术指标（EMA、RSI等）
"""

import pandas as pd
import numpy as np
from ta.trend import EMAIndicator
from ta.momentum import RSIIndicator
import os
from typing import Optional, List
import warnings

warnings.filterwarnings('ignore')


class TechnicalIndicators:
    """技术指标计算器"""

    def __init__(self, data: pd.DataFrame):
        """
        初始化技术指标计算器

        Args:
            data: 包含OHLCV数据的DataFrame，必须包含'close'列
        """
        self.data = data.copy()
        self._validate_data()

    def _validate_data(self):
        """验证数据格式"""
        required_columns = ['close']
        missing = [col for col in required_columns if col not in self.data.columns]

        if missing:
            raise ValueError(f"数据缺少必要的列: {missing}")

        if self.data.empty:
            raise ValueError("输入数据为空")

        if self.data['close'].isnull().all():
            raise ValueError("收盘价列全部为空值")

    def calculate_ema(self, period: int, column_name: Optional[str] = None) -> pd.Series:
        """
        计算指数移动平均线(EMA)

        Args:
            period: EMA周期
            column_name: 输出列名，默认为'ema_{period}'

        Returns:
            EMA值的Series
        """
        if column_name is None:
            column_name = f'ema_{period}'

        ema_indicator = EMAIndicator(close=self.data['close'], window=period)
        ema_values = ema_indicator.ema_indicator()

        print(f"计算 EMA-{period}: 前{period}个值为NaN（预热期）")

        return ema_values

    def calculate_rsi(self, period: int = 14, column_name: Optional[str] = None) -> pd.Series:
        """
        计算相对强弱指数(RSI)

        Args:
            period: RSI周期，默认14
            column_name: 输出列名，默认为'rsi_{period}'

        Returns:
            RSI值的Series (0-100)
        """
        if column_name is None:
            column_name = f'rsi_{period}'

        rsi_indicator = RSIIndicator(close=self.data['close'], window=period)
        rsi_values = rsi_indicator.rsi()

        print(f"计算 RSI-{period}: 前{period}个值为NaN（预热期）")

        return rsi_values

    def add_all_indicators(self,
                          ema_periods: List[int] = [12, 144, 169],
                          rsi_period: int = 14) -> pd.DataFrame:
        """
        一次性计算并添加所有技术指标

        Args:
            ema_periods: EMA周期列表，默认[12, 144, 169]
            rsi_period: RSI周期，默认14

        Returns:
            添加了所有指标列的DataFrame
        """
        result = self.data.copy()

        print(f"\n开始计算技术指标...")
        print(f"原始数据形状: {result.shape}")

        # 计算所有EMA
        for period in ema_periods:
            col_name = f'ema_{period}'
            result[col_name] = self.calculate_ema(period, col_name)

        # 计算RSI
        col_name = f'rsi_{rsi_period}'
        result[col_name] = self.calculate_rsi(rsi_period, col_name)

        # 统计NaN情况
        max_period = max(ema_periods + [rsi_period])
        nan_count = result.isnull().sum()

        print(f"\n指标计算完成!")
        print(f"最大预热周期: {max_period}")
        print(f"\n各列NaN统计:")
        for col, count in nan_count.items():
            if count > 0:
                print(f"  {col}: {count} 个NaN值")

        print(f"\n有效数据行数: {result.dropna().shape[0]} / {result.shape[0]}")

        return result

    def add_ema_12(self) -> pd.DataFrame:
        """添加EMA 12均线"""
        result = self.data.copy()
        result['ema_12'] = self.calculate_ema(12)
        return result

    def add_ema_144(self) -> pd.DataFrame:
        """添加EMA 144均线"""
        result = self.data.copy()
        result['ema_144'] = self.calculate_ema(144)
        return result

    def add_ema_169(self) -> pd.DataFrame:
        """添加EMA 169均线"""
        result = self.data.copy()
        result['ema_169'] = self.calculate_ema(169)
        return result

    def add_rsi(self, period: int = 14) -> pd.DataFrame:
        """添加RSI指标"""
        result = self.data.copy()
        result[f'rsi_{period}'] = self.calculate_rsi(period)
        return result


def process_csv_file(input_path: str,
                     output_path: Optional[str] = None,
                     ema_periods: List[int] = [12, 144, 169],
                     rsi_period: int = 14) -> pd.DataFrame:
    """
    处理CSV文件，添加技术指标

    Args:
        input_path: 输入CSV文件路径
        output_path: 输出CSV文件路径，默认为 input_path_with_indicators.csv
        ema_periods: EMA周期列表
        rsi_period: RSI周期

    Returns:
        添加了指标的DataFrame
    """
    # 读取数据
    print(f"读取数据文件: {input_path}")
    data = pd.read_csv(input_path)

    # 确保timestamp列是datetime类型
    if 'timestamp' in data.columns:
        data['timestamp'] = pd.to_datetime(data['timestamp'])

    print(f"加载数据: {len(data)} 条记录")
    print(f"列名: {list(data.columns)}")

    # 计算指标
    indicator_calculator = TechnicalIndicators(data)
    result = indicator_calculator.add_all_indicators(ema_periods, rsi_period)

    # 保存结果
    if output_path is None:
        base_name = os.path.splitext(input_path)[0]
        output_path = f"{base_name}_with_indicators.csv"

    result.to_csv(output_path, index=False)
    print(f"\n结果已保存到: {output_path}")
    print(f"输出数据形状: {result.shape}")

    # 显示前几行
    print(f"\n数据预览（前5行）:")
    print(result.head())

    # 显示统计信息
    print(f"\n指标统计信息:")
    indicator_cols = [col for col in result.columns if col.startswith(('ema_', 'rsi_'))]
    print(result[indicator_cols].describe())

    return result


def main():
    """主函数示例"""
    # 获取当前脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # 默认输入文件路径
    input_file = os.path.join(script_dir, "XAUUSD_5min.csv")

    # 检查文件是否存在
    if not os.path.exists(input_file):
        print(f"错误: 找不到数据文件 {input_file}")
        print("请先运行 data_fetcher.py 获取数据")
        return None

    # 处理数据
    print("=" * 60)
    print("XAUUSD 技术指标计算")
    print("=" * 60)

    result = process_csv_file(
        input_path=input_file,
        ema_periods=[12, 144, 169],  # EMA 12, 144, 169
        rsi_period=14                 # RSI 14
    )

    return result


if __name__ == "__main__":
    result_data = main()
