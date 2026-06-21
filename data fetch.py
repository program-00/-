import baostock as bs
import pandas as pd

# 登录（无需账号）
lg = bs.login()
print('login respond error_code:'+lg.error_code)

# 天承科技代码：sh.688603，时间范围2023-06-15到2026-06-15
rs = bs.query_history_k_data_plus(
    "sh.688603",
    fields="date,close",  # 只拿日期和收盘价
    start_date="2023-06-15",
    end_date="2026-06-15",
    frequency="d",  # 日线数据
    adjustflag="3"  # 不复权（如需前复权改"1"）
)

# 转成DataFrame并保存
data_list = []
while (rs.error_code == '0') & rs.next():
    data_list.append(rs.get_row_data())
df = pd.DataFrame(data_list, columns=rs.fields)

df.to_csv("天承科技近3年收盘价.csv", index=False, encoding="utf-8")
print("数据已保存到当前文件夹！")

# 登出
bs.logout()