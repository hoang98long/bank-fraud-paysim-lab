"""Baseline: Logistic Regression; chuẩn hóa chỉ fit trên train."""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from config import SHOW_PROGRESS, LOG_PERIOD
from common import train_data, save_model, SEED, USE_WEIGHT

X_train, y_train, _ = train_data()
class_weight = 'balanced' if USE_WEIGHT else None
model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight=class_weight,max_iter=400,random_state=SEED, verbose=int(SHOW_PROGRESS)))
model.fit(X_train, y_train)
print('Logistic coefficients:', model[-1].coef_)
print('Bias:', model[-1].intercept_)
save_model(model,'logistic')
