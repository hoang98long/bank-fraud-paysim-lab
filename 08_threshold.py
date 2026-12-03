"""Chọn model bằng validation AP, ngưỡng bằng chi phí giả định; test chỉ đánh giá sau khi khóa."""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, ConfusionMatrixDisplay
from common import OUTPUT,NAMES,load_model,load_split,metrics,write_json

p=argparse.ArgumentParser()
p.add_argument('--model',choices=NAMES,default=None)
p.add_argument('--cost-fp',type=float,default=1)
p.add_argument('--cost-fn',type=float,default=50)
a=p.parse_args()
if a.cost_fp<=0 or a.cost_fn<=0: p.error('Chi phí phải dương')
name=a.model or pd.read_csv(OUTPUT/'07_validation_metrics.csv').iloc[0]['model']
model=load_model(name)
X_val,y_val=load_split('val'); scores=model.predict_proba(X_val)[:,1].astype('float64')
# roc_curve liệt kê toàn bộ ngưỡng phân biệt, kể cả phương án không cảnh báo.
fpr,tpr,thresholds=roc_curve(y_val,scores,drop_intermediate=False)
thresholds=np.where(np.isinf(thresholds),np.nextafter(1.0,2.0),thresholds.astype('float64'))
# Score float64 để ngưỡng >1 không bị làm tròn về 1 trong so sánh.
n_pos=int(y_val.sum()); n_neg=len(y_val)-n_pos
fp=np.rint(fpr*n_neg).astype(int); tp=np.rint(tpr*n_pos).astype(int); fn=n_pos-tp
cost=a.cost_fp*fp+a.cost_fn*fn
idx=int(np.argmin(cost)); threshold=float(thresholds[idx])
precision=np.divide(tp,tp+fp,out=np.zeros_like(tpr),where=(tp+fp)>0)
f1=np.divide(2*precision*tpr,precision+tpr,out=np.zeros_like(tpr),where=(precision+tpr)>0)
print('Best validation F1 threshold:',thresholds[int(np.argmax(f1))])
print('Selected by cost:',name,threshold,'cost=',cost[idx])
rows=[]
for t in [0.1,0.3,0.5,0.7,0.9,threshold]:
    m=metrics(y_val,scores,t); rows.append({**m,'cost':a.cost_fp*m['fp']+a.cost_fn*m['fn']})
pd.DataFrame(rows).to_csv(OUTPUT/'08_validation_thresholds.csv',index=False)
print(pd.DataFrame(rows)[['threshold','precision','recall','f1','fp','fn','alerts','cost']].to_string(index=False))
fig,ax=plt.subplots(); ax.plot(thresholds,cost); ax.axvline(threshold,ls='--',color='red')
ax.set(xlabel='Threshold',ylabel='Validation cost (illustrative units)',title=name); fig.tight_layout()
fig.savefig(OUTPUT/'08_threshold_cost.png',dpi=150); plt.close(fig)
write_json(OUTPUT/'08_selected.json',dict(model=name,threshold=threshold,cost_fp=a.cost_fp,cost_fn=a.cost_fn))
# Test chỉ sau khi khóa cấu hình. Không dùng kết quả test để chỉnh ngưỡng.
X_test,y_test=load_split('test'); s=model.predict_proba(X_test)[:,1].astype('float64')
test_rows=[]
for t in [.5,threshold]:
    m=metrics(y_test,s,t); test_rows.append({**m,'cost':a.cost_fp*m['fp']+a.cost_fn*m['fn']})
pd.DataFrame(test_rows).to_csv(OUTPUT/'08_test_metrics.csv',index=False)
print('FINAL TEST:\n',pd.DataFrame(test_rows).to_string(index=False))
fig,ax=plt.subplots(); ConfusionMatrixDisplay.from_predictions(y_test,(s>=threshold).astype(int),labels=[0,1],ax=ax)
ax.set_title('Final test confusion matrix'); fig.tight_layout(); fig.savefig(OUTPUT/'08_test_confusion.png',dpi=150); plt.close(fig)
