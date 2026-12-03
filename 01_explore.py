"""EDA: vì sao Accuracy không đủ?"""
import matplotlib.pyplot as plt
from common import read_raw, OUTPUT

df = read_raw()
print(df.head().to_string(index=False))
print('Shape (các cột được sử dụng):',df.shape)
print('Missing values:\n',df.isna().sum())
counts = df['isFraud'].value_counts().sort_index()
print('Class counts:\n',counts)
print('Fraud rate:',df['isFraud'].mean())
print('Accuracy nếu luôn dự đoán bình thường:',1-df['isFraud'].mean())
by_type = df.groupby('type',observed=True)['isFraud'].agg(['count','sum','mean'])
print('Fraud by type:\n',by_type)
fig, ax = plt.subplots()
counts.plot.bar(ax=ax,logy=True,rot=0)
ax.set(xlabel='Class (0=normal, 1=fraud)',ylabel='Count (log scale)',title='Class imbalance')
fig.tight_layout(); fig.savefig(OUTPUT/'01_class_imbalance.png',dpi=150); plt.close(fig)
fig, ax = plt.subplots()
(by_type['mean']*100).plot.bar(ax=ax,rot=20)
ax.set(ylabel='Fraud rate (%)',title='Fraud rate by transaction type')
fig.tight_layout(); fig.savefig(OUTPUT/'01_fraud_by_type.png',dpi=150); plt.close(fig)
