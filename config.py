# Config file for the project

# Data source
DATA_SOURCE = "twelvedata"

# Data source configuration
TWELVEDATA_DATA_CONFIG = {
    "symbol": "XAU/USD",
    "interval": "5min",  # 交易周期：5分钟
    "outputsize": 5000,  # 数据条数：5000条 × 5分钟 ≈ 17天连续数据 ≈ 约1个月交易数据（考虑市场休市时间）
    "start_date": None,  # 开始日期（可选，默认为最新数据）
    "end_date": None     # 结束日期（可选，默认为最新数据）
}

# Indicators configuration
INDICATORS_CONFIG = {
    "ema_periods": [12, 144, 169],
    "rsi_period": 14,
    "ema_colors": {
        12: '#2196F3',   # 蓝色
        144: '#FFC107',  # 黄色
        169: '#FF9800'   # 橙色
    }
}
