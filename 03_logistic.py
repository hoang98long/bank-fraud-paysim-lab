"""Baseline: Logistic Regression; chuẩn hóa chỉ fit trên train."""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import train_data, save_model

X_train, y_train, _ = train_data()
model = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced',max_iter=400,random_state=42))
model.fit(X_train, y_train)
print('Logistic coefficients:',model[-1].coef_)
save_model(model,'logistic')
