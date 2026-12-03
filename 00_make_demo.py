"""Dữ liệu GIẢ LẬP RIÊNG để chạy thử khi chưa có PaySim. Không dùng báo cáo kết quả PaySim."""
import numpy as np
import pandas as pd
from common import RAW, SEED, TYPES

if RAW.exists():
    raise SystemExit(f'{RAW} đã tồn tại; không ghi đè dữ liệu.')
rng = np.random.default_rng(SEED)
n = 80000
step = rng.integers(1, 500, n)
type_ = rng.choice(TYPES, n, p=[.2,.32,.02,.32,.14])
balance = rng.lognormal(10, 2, n)
amount = rng.lognormal(9, 2, n)
y = ((rng.random(n) < .006) & np.isin(type_, ['TRANSFER','CASH_OUT'])).astype(int)
# Tạo tín hiệu học được nhưng có nhiễu, không sao chép dữ liệu thật.
amount[y == 1] = balance[y == 1] * rng.uniform(.65,1.3, y.sum())
balance[y == 1] *= rng.uniform(1, 2, y.sum())
dest = rng.lognormal(10, 2, n)
df = pd.DataFrame(dict(step=step,type=type_,amount=amount,oldbalanceOrg=balance,
    oldbalanceDest=dest,isFraud=y)).sort_values('step')
df.to_csv(RAW,index=False)
print('DEMO ONLY:', RAW, 'rows=',len(df),'fraud=',y.sum())
