"""Bagging, chọn đặc trưng ngẫu nhiên, giới hạn độ sâu."""
from sklearn.ensemble import RandomForestClassifier
from common import train_data, save_model, JOBS

X_train, y_train, _ = train_data()
model = RandomForestClassifier(n_estimators=60,max_depth=12,min_samples_leaf=5,
    max_features='sqrt',class_weight='balanced',random_state=42,n_jobs=JOBS)
model.fit(X_train,y_train)
save_model(model,'random_forest')
