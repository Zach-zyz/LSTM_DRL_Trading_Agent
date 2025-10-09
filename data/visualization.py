"""
K线图可视化模块
TradingView风格的专业图表，包含K线、EMA均线和RSI指标
"""

import pandas as pd
import mplfinance as mpf
import matplotlib.pyplot as plt
from typing import Optional, List, Tuple
import os
import warnings
import config

warnings.filterwarnings('ignore')


class ChartVisualizer:
    """K线图可视化器 - TradingView风格"""

    def __init__(self, data: pd.DataFrame):
        """
        初始化可视化器

        Args:
            data: 包含OHLCV数据的DataFrame
                 必须包含: timestamp, open, high, low, close
                 可选包含: ema_12, ema_144, ema_169, rsi_14
        """
        self.data = data.copy()
        self._prepare_data()

    def _prepare_data(self):
        """准备数据格式"""
        # 确保timestamp是datetime类型并设为索引
        if 'timestamp' in self.data.columns:
            self.data['timestamp'] = pd.to_datetime(self.data['timestamp'])
            self.data.set_index('timestamp', inplace=True)

        # 验证必要的列
        required_cols = ['open', 'high', 'low', 'close']
        missing = [col for col in required_cols if col not in self.data.columns]
        if missing:
            raise ValueError(f"数据缺少必要的列: {missing}")

        # 去除NaN值（特别是EMA预热期的NaN）
        self.data_clean = self.data.dropna()

        print(f"数据准备完成:")
        print(f"  原始数据: {len(self.data)} 行")
        print(f"  清洗后数据: {len(self.data_clean)} 行")
        print(f"  可用列: {list(self.data_clean.columns)}")

    def create_tradingview_style(self):
        """创建TradingView风格的配色方案"""
        # 定义颜色：绿色上涨，红色下跌
        mc = mpf.make_marketcolors(
            up='#26a69a',      # 绿色（上涨）
            down='#ef5350',    # 红色（下跌）
            edge='inherit',    # 边框颜色继承填充色
            wick='inherit',    # 影线颜色继承填充色
            volume='in',       # 成交量颜色跟随K线
            alpha=0.9         # 透明度
        )

        # 创建自定义样式
        style = mpf.make_mpf_style(
            marketcolors=mc,
            gridstyle='-',           # 网格线样式
            gridcolor='#e1e1e1',     # 网格线颜色
            facecolor='white',       # 背景色
            figcolor='white',        # 图形背景色
            y_on_right=True          # Y轴在右侧（TradingView风格）
        )

        return style

    def plot_candlestick(self,
                        title: str = f"{config.TWELVEDATA_DATA_CONFIG['symbol']} {config.TWELVEDATA_DATA_CONFIG['interval']} Chart",
                        figsize: Tuple[int, int] = (16, 9),
                        show_volume: bool = False):
        """
        绘制基础K线图（无指标）

        Args:
            title: 图表标题
            figsize: 图表大小 (宽, 高)
            show_volume: 是否显示成交量
        """
        style = self.create_tradingview_style()

        mpf.plot(
            self.data_clean,
            type='candle',
            style=style,
            title=title,
            ylabel='Price (USD)',
            volume=show_volume,
            figsize=figsize,
            tight_layout=True
        )

    def plot_with_indicators(self,
                            title: str = f"{config.TWELVEDATA_DATA_CONFIG['symbol']} {config.TWELVEDATA_DATA_CONFIG['interval']} Chart with Indicators",
                            figsize: Tuple[int, int] = (16, 10),
                            save_path: Optional[str] = None,
                            show: bool = True):
        """
        绘制带指标的完整图表（K线 + EMA + RSI）

        Args:
            title: 图表标题
            figsize: 图表大小
            save_path: 保存路径（如果提供）
            show: 是否显示图表
        """
        style = self.create_tradingview_style()

        # 准备添加的指标线条
        addplot_list = []

        # 循环添加所有配置的 EMA 线
        for period in config.INDICATORS_CONFIG['ema_periods']:
            ema_col = f'ema_{period}'
            if ema_col in self.data_clean.columns:
                color = config.INDICATORS_CONFIG['ema_colors'].get(period, '#808080')  # 默认灰色
                addplot_list.append(
                    mpf.make_addplot(
                        self.data_clean[ema_col],
                        color=color,
                        width=1.5,
                        label=f'EMA {period}'
                    )
                )

        # 添加 RSI 到下方子图 (panel=1)
        if f'rsi_{config.INDICATORS_CONFIG["rsi_period"]}' in self.data_clean.columns:
            addplot_list.append(
                mpf.make_addplot(
                    self.data_clean[f'rsi_{config.INDICATORS_CONFIG["rsi_period"]}'],
                    panel=1,             # 放在第二个面板（下方）
                    color='#9C27B0',     # 紫色
                    width=1.5,
                    ylabel='RSI',
                    ylim=(0, 100),       # RSI范围 0-100
                    label=f'RSI {config.INDICATORS_CONFIG["rsi_period"]}'
                )
            )

            # 添加RSI超买超卖线
            rsi_70 = pd.Series([70] * len(self.data_clean), index=self.data_clean.index)
            rsi_30 = pd.Series([30] * len(self.data_clean), index=self.data_clean.index)

            addplot_list.append(
                mpf.make_addplot(
                    rsi_70,
                    panel=1,
                    color='red',
                    width=0.8,
                    linestyle='--',
                    alpha=0.5
                )
            )

            addplot_list.append(
                mpf.make_addplot(
                    rsi_30,
                    panel=1,
                    color='green',
                    width=0.8,
                    linestyle='--',
                    alpha=0.5
                )
            )

        # 绘制图表
        fig, axes = mpf.plot(
            self.data_clean,
            type='candle',
            style=style,
            title=title,
            ylabel='Price (USD)',
            addplot=addplot_list if addplot_list else None,
            figsize=figsize,
            panel_ratios=(3, 1) if f'rsi_{config.INDICATORS_CONFIG["rsi_period"]}' in self.data_clean.columns else (1,),  # 主图:RSI = 3:1
            tight_layout=True,
            returnfig=True,
            volume=False  # 不显示成交量（因为外汇数据volume为0）
        )

        # 添加图例
        if addplot_list:
            axes[0].legend([f'EMA {period}' for period in config.INDICATORS_CONFIG['ema_periods']], loc='upper left', fontsize=10)

        # 保存图表
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"\n图表已保存到: {save_path}")

        # 显示图表
        if show:
            plt.show()

        return fig, axes

    def plot_recent_data(self,
                        periods: int = 100,
                        title: Optional[str] = None,
                        save_path: Optional[str] = None):
        """
        绘制最近N个周期的数据（用于查看最新行情）

        Args:
            periods: 显示最近多少个周期，默认100
            title: 图表标题
            save_path: 保存路径
        """
        # 获取最近的数据
        recent_data = self.data_clean.tail(periods)

        if title is None:
            title = f"XAUUSD - Last {periods} Periods"

        # 临时创建一个新的visualizer
        temp_viz = ChartVisualizer(recent_data.reset_index())
        temp_viz.plot_with_indicators(title=title, save_path=save_path)


def plot_from_csv(csv_path: str,
                  output_path: Optional[str] = None,
                  show: bool = True,
                  recent_periods: Optional[int] = None):
    """
    直接从CSV文件绘制图表（便捷函数）

    Args:
        csv_path: CSV文件路径
        output_path: 图表保存路径
        show: 是否显示图表
        recent_periods: 如果指定，只显示最近N个周期
    """
    print("=" * 60)
    print("XAUUSD K线图可视化 - TradingView风格")
    print("=" * 60)

    # 读取数据
    print(f"\n读取数据: {csv_path}")
    data = pd.read_csv(csv_path)

    # 创建可视化器
    visualizer = ChartVisualizer(data)

    # 绘制图表
    if recent_periods:
        visualizer.plot_recent_data(
            periods=recent_periods,
            save_path=output_path
        )
    else:
        visualizer.plot_with_indicators(
            save_path=output_path,
            show=show
        )


def main():
    """主函数示例"""
    import sys
    import glob

    # 获取当前脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # 自动查找最新的带指标的数据文件
    pattern = os.path.join(script_dir, "*_with_indicators.csv")
    matching_files = glob.glob(pattern)

    if not matching_files:
        print(f"错误: 找不到符合模式 '*_with_indicators.csv' 的数据文件")
        print("请先运行 indicators.py 生成带指标的数据")
        return

    # 使用最新修改的文件
    input_file = max(matching_files, key=os.path.getmtime)
    print(f"使用数据文件: {os.path.basename(input_file)}")

    # 输出文件路径
    output_file = os.path.join(script_dir, "XAUUSD_chart.png")

    # 检查命令行参数
    if len(sys.argv) > 1 and sys.argv[1] == '--save-only':
        # 只保存，不显示
        print("\n模式: 仅保存图表，不显示窗口")
        plot_from_csv(
            csv_path=input_file,
            output_path=output_file,
            show=False
        )
    elif len(sys.argv) > 1 and sys.argv[1] == '--recent':
        # 只显示最近的数据
        periods = int(sys.argv[2]) if len(sys.argv) > 2 else 100
        print(f"\n模式: 显示最近 {periods} 个周期")
        plot_from_csv(
            csv_path=input_file,
            recent_periods=periods,
            output_path=output_file,
            show=False
        )
    else:
        # 默认: 显示所有数据（交互模式）
        print("\n模式: 交互显示所有数据")
        print("提示: 使用 --save-only 只保存图表")
        print("      使用 --recent N 只显示最近N个周期\n")
        plot_from_csv(
            csv_path=input_file,
            show=True,
            output_path=None
        )


if __name__ == "__main__":
    main()
