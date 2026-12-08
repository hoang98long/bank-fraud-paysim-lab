"""Global SHAP trên mẫu Validation; local SHAP cho mẫu đầu tiên."""
import joblib
from common import BUNDLE, OUTPUT, SEED, load_split
from config import SHAP_SAMPLES
from shap_utils import make_explainer, explain
import matplotlib.pyplot as plt
import shap

bundle = joblib.load(BUNDLE)
X_val, _ = load_split('val')
Xs = X_val.sample(n=min(SHAP_SAMPLES, len(X_val)), random_state=SEED)
explainer = make_explainer(bundle)
sv = explain(bundle, explainer, Xs)
for name, plot, values in [('bar', shap.plots.bar, sv),
                           ('beeswarm', shap.plots.beeswarm, sv),
                           ('waterfall', shap.plots.waterfall, sv[0])]:
    plot(values, show=False)
    plt.savefig(OUTPUT / f'09_shap_{name}.png', dpi=150, bbox_inches='tight')
    plt.close('all')
print('Explained:', bundle['name'], '| Samples:', len(Xs))
