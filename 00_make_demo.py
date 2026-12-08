"""Dữ liệu tự sinh để kiểm thử; KHÔNG phải PaySim."""
import numpy as np
import pandas as pd
from common import RAW, SEED, TYPES
from config import USE_DEMO

N_ROWS = 80_000
if not USE_DEMO:
    raise SystemExit('Đặt USE_DEMO = True trong config.py trước khi tạo demo.')
if RAW.exists():
    raise SystemExit(f'{RAW} đã tồn tại; không ghi đè.')
rng = np.random.default_rng(SEED)
step = rng.integers(1, 744, N_ROWS)
kind = rng.choice(TYPES, N_ROWS, p=[.22, .35, .01, .34, .08])
amount = rng.lognormal(10, 1.5, N_ROWS).round(2)
prob = .0005 + .009*np.isin(kind, ['TRANSFER', 'CASH_OUT'])
prob += .018*((kind == 'TRANSFER') & (amount > 100_000))
df = pd.DataFrame(dict(step=step, type=kind, amount=amount,
    isFraud=(rng.random(N_ROWS) < prob).astype(int))).sort_values('step')
df.to_csv(RAW, index=False)
print('DEMO ONLY:', RAW, '| Rows:', len(df), '| Fraud:', df.isFraud.sum())
