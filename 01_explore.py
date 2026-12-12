"""EDA: vì sao Accuracy không đủ?"""
from common import read_raw, OUTPUT
import matplotlib.pyplot as plt
from plot_utils import save_plot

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
save_plot(fig, '01_class_imbalance.png')
fig, ax = plt.subplots()
(by_type['mean']*100).plot.bar(ax=ax,rot=20)
ax.set(ylabel='Fraud rate (%)',title='Fraud rate by transaction type')
save_plot(fig, '01_fraud_by_type.png')
