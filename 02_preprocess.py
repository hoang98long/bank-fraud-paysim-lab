"""Chia theo thời gian trước khi lấy mẫu. Không thay đổi tỷ lệ lớp validation/test một cách chủ ý."""
import argparse
import pandas as pd
from common import read_raw, features, PROCESSED, SEED, write_json

p = argparse.ArgumentParser()
p.add_argument('--train-neg',type=int,default=100000,help='Số giao dịch bình thường tối đa trong train; 0=all')
p.add_argument('--eval-max',type=int,default=150000,help='Số dòng tối đa mỗi validation/test; 0=all')
a = p.parse_args()
if a.train_neg < 0 or a.eval_max < 0: p.error('Giá trị không được âm')
df = read_raw()
# Mốc nguyên theo step; mọi giao dịch cùng step thuộc cùng một tập.
t1,t2 = df['step'].quantile([.6,.8]).astype(int).tolist()
if t1 >= t2: raise ValueError('Không đủ mốc thời gian riêng biệt để chia.')
parts = {'train':df[df.step<=t1], 'val':df[(df.step>t1)&(df.step<=t2)], 'test':df[df.step>t2]}
summary = {}
for name, part in parts.items():
    if part.isFraud.nunique()!=2: raise ValueError(f'{name} thiếu một lớp; cần kiểm tra dữ liệu.')
    before = len(part); prevalence = float(part.isFraud.mean())
    if name=='train' and a.train_neg:
        normal = part[part.isFraud==0]; fraud = part[part.isFraud==1]
        part = pd.concat([normal.sample(n=min(len(normal),a.train_neg),random_state=SEED),fraud])
    elif name!='train' and a.eval_max and len(part)>a.eval_max:
        # Stratified sample giữ tỷ lệ fraud xấp xỉ cửa sổ thời gian gốc.
        n1 = max(1, min(a.eval_max-1, round(a.eval_max*prevalence)))
        if a.eval_max < 2: raise ValueError('--eval-max phải >=2 hoặc 0')
        part = pd.concat([part[part.isFraud==1].sample(n=min(n1,int(part.isFraud.sum())),random_state=SEED),
            part[part.isFraud==0].sample(n=min(a.eval_max-n1,int((part.isFraud==0).sum())),random_state=SEED)])
    part = part.sample(frac=1,random_state=SEED).reset_index(drop=True)
    x = features(part); x['isFraud'] = part['isFraud']
    x.to_csv(PROCESSED/f'{name}.csv',index=False)
    summary[name] = dict(original_rows=before,original_fraud_rate=prevalence,rows=len(x),
        fraud=int(x.isFraud.sum()),fraud_rate=float(x.isFraud.mean()),step_min=int(part.step.min()),step_max=int(part.step.max()))
    print(name,summary[name])
write_json(PROCESSED/'split_info.json',dict(cutoffs=[t1,t2],splits=summary))
