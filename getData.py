import akshare as ak

# 注意：该接口返回的数据只有最近一个交易日的有开盘价，其他日期开盘价为 0
stock_zh_a_hist_min_em_df = ak.stock_zh_a_hist_min_em(symbol="689009", start_date="2025-09-28 09:30:00", end_date="2025-09-30 15:00:00", period="5", adjust="")
