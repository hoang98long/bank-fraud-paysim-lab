"""So sánh 4 mô hình trên validation, chưa dùng test để chọn mô hình."""
import pandas as pd
from sklearn.metrics import PrecisionRecallDisplay
from common import NAMES,load_split,load_model,metrics,OUTPUT
import matplotlib.pyplot as plt

X_val,y_val = load_split('val')
from plot_utils import plot_metrics, plot_confusions, save_table, teaching_plots, save_plot
rows = []
val_scores = {}
fig,ax = plt.subplots()
for name in NAMES:
    model = load_model(name)
    scores = model.predict_proba(X_val)[:,1].astype('float64')
    val_scores[name] = scores
    rows.append(dict(model=name,**metrics(y_val,scores)))
    PrecisionRecallDisplay.from_predictions(y_val,scores,name=name,ax=ax)
ax.axhline(y_val.mean(),ls='--',color='gray',label='Fraud prevalence')
ax.legend(); ax.set_title('Validation precision-recall'); fig.tight_layout()
save_plot(fig, '07_precision_recall.png')
results = pd.DataFrame(rows).sort_values('ap',ascending=False)
results.to_csv(OUTPUT/'07_validation_metrics.csv',index=False)
print(results.to_string(index=False,float_format=lambda v:f'{v:.5f}'))
print('Best validation AP:',results.iloc[0]['model'])

teaching_plots()
save_table(results, '07_validation_metrics.html')
plot_metrics(results, '07_model_comparison.png', 'Validation - Threshold 0.5')
plot_confusions(y_val, val_scores, dict.fromkeys(NAMES, .5), '07_confusion_matrices.png', 'Validation - Threshold 0.5')
