"""Chấm điểm giao dịch mới bằng model và ngưỡng đã khóa."""
import argparse,json
import pandas as pd
from common import OUTPUT,TYPES,features,load_model

p=argparse.ArgumentParser()
p.add_argument('--step',type=int,default=400)
p.add_argument('--type',choices=TYPES,default='TRANSFER')
p.add_argument('--amount',type=float,default=200000)
p.add_argument('--oldbalanceOrg',type=float,default=200000)
p.add_argument('--oldbalanceDest',type=float,default=5000)
a=p.parse_args()
if min(a.amount,a.oldbalanceOrg,a.oldbalanceDest)<0 or a.step<1: p.error('Số tiền/số dư không âm; step >=1')
config=json.loads((OUTPUT/'08_selected.json').read_text(encoding='utf-8'))
model=load_model(config['model']); tx=pd.DataFrame([vars(a)])
score=float(model.predict_proba(features(tx))[0,1]); t=config['threshold']
print(tx.to_string(index=False)); print(f"Model: {config['model']} | score: {score:.6f} | threshold: {t:.6f}")
print('REVIEW / chuyển kiểm tra' if score>=t else 'NO ALERT / không cảnh báo')
print('Điểm chưa hiệu chuẩn, không phải xác suất gian lận thực tế; không tự động kết luận gian lận.')
