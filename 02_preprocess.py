"""Chia thời gian, undersampling Train, tạo features và lưu split."""
from uuid import uuid4
import pandas as pd
from common import read_raw, features, PROCESSED, SEED, write_json, TYPES, BUNDLE, OUTPUT
from config import TRAIN_NEG, CLIP_QUANTILE

if TRAIN_NEG < 0 or (CLIP_QUANTILE is not None and not 0 < CLIP_QUANTILE <= 1):
    raise ValueError('Kiểm tra TRAIN_NEG và CLIP_QUANTILE.')
df = read_raw()
t1, t2 = df.step.quantile([.6, .8]).astype(int)
if t1 >= t2:
    raise ValueError('Không đủ mốc thời gian để chia.')
parts = {'train': df[df.step <= t1],
         'val': df[(df.step > t1) & (df.step <= t2)],
         'test': df[df.step > t2]}
del df
for name, part in parts.items():
    if part.isFraud.nunique() != 2:
        raise ValueError(f'{name} thiếu một lớp; kiểm tra dữ liệu.')

# Vô hiệu hóa bundle cũ khi bắt đầu một lần tiền xử lý mới.
BUNDLE.unlink(missing_ok=True)
(OUTPUT / '08_selected.json').unlink(missing_ok=True)
(PROCESSED / 'split_info.json').unlink(missing_ok=True)
summary = {}
amount_cap = None
for name, part in parts.items():
    before = len(part)
    prevalence = float(part.isFraud.mean())
    if name == 'train':
        normal = part[part.isFraud == 0]
        fraud = part[part.isFraud == 1]
        if TRAIN_NEG > 0:
            normal = normal.sample(n=min(TRAIN_NEG, len(normal)), random_state=SEED)
        part = pd.concat([normal, fraud]).sample(frac=1, random_state=SEED)
        del normal, fraud
        if CLIP_QUANTILE is not None:
            amount_cap = float(part.amount.quantile(CLIP_QUANTILE))
    # Validation và Test giữ nguyên, không cân bằng hoặc lấy mẫu.
    X = features(part, amount_cap)
    feature_names = X.columns.tolist()
    X['isFraud'] = part.isFraud
    X.to_csv(PROCESSED / f'{name}.csv', index=False)
    summary[name] = dict(original_rows=before, original_fraud_rate=prevalence,
        rows=len(X), fraud=int(X.isFraud.sum()), fraud_rate=float(X.isFraud.mean()),
        step_min=int(part.step.min()), step_max=int(part.step.max()))
    print(name, summary[name])
    del X
write_json(PROCESSED / 'split_info.json', dict(split_id=uuid4().hex,
    cutoffs=[int(t1), int(t2)], amount_cap=amount_cap, types=TYPES,
    feature_names=feature_names, splits=summary))
print('Features:', feature_names, '| amount_cap:', amount_cap)
