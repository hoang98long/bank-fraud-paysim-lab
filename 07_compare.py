"""So sánh 4 mô hình trên validation, chưa dùng test để chọn mô hình."""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import PrecisionRecallDisplay
from common import NAMES,load_split,load_model,metrics,OUTPUT

X_val,y_val = load_split('val')
rows = []
fig,ax = plt.subplots()
for name in NAMES:
    model = load_model(name)
    scores = model.predict_proba(X_val)[:,1]
    rows.append(dict(model=name,**metrics(y_val,scores)))
    PrecisionRecallDisplay.from_predictions(y_val,scores,name=name,ax=ax)
ax.axhline(y_val.mean(),ls='--',color='gray',label='Fraud prevalence')
ax.legend(); ax.set_title('Validation precision-recall'); fig.tight_layout()
fig.savefig(OUTPUT/'07_precision_recall.png',dpi=150); plt.close(fig)
results = pd.DataFrame(rows).sort_values('ap',ascending=False)
results.to_csv(OUTPUT/'07_validation_metrics.csv',index=False)
print(results.to_string(index=False,float_format=lambda v:f'{v:.5f}'))
print('Best validation AP:',results.iloc[0]['model'])
