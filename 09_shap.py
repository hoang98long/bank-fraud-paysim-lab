"""TreeSHAP cho XGBoost (cố định để minh họa, có thể khác model được chọn)."""
import numpy as np
import matplotlib.pyplot as plt
import shap
from common import load_model,load_split,OUTPUT,SEED

model=load_model('xgboost'); X_val,y_val=load_split('val')
# Mẫu đại diện ngẫu nhiên cho global; ví dụ local là giao dịch điểm cao nhất trên mẫu.
X=X_val.sample(n=min(1000,len(X_val)),random_state=SEED)
explainer=shap.TreeExplainer(model)
values=explainer(X)
shap.plots.bar(values,show=False); plt.tight_layout(); plt.savefig(OUTPUT/'09_shap_bar.png',dpi=150,bbox_inches='tight'); plt.close('all')
shap.plots.beeswarm(values,show=False); plt.tight_layout(); plt.savefig(OUTPUT/'09_shap_beeswarm.png',dpi=150,bbox_inches='tight'); plt.close('all')
scores=model.predict_proba(X)[:,1]; i=int(np.argmax(scores))
shap.plots.waterfall(values[i],show=False); plt.tight_layout(); plt.savefig(OUTPUT/'09_shap_waterfall.png',dpi=150,bbox_inches='tight'); plt.close('all')
print('Explained model: XGBoost (raw log-odds), score=',float(scores[i]),'true label=',int(y_val.loc[X.index[i]]))
print('base + sum(SHAP)=',float(values[i].base_values+values[i].values.sum()))
