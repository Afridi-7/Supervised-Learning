# src/train.py
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBClassifier

RANDOM_STATE = 42

def get_models():
    models = {
        "Logistic Regression": LogisticRegression(class_weight="balanced",
                                                  max_iter=1000,
                                                  random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                               n_jobs=-1, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    }
    try:
        models["XGBoost"] = XGBClassifier(n_estimators=200, use_label_encoder=False,
                                         eval_metric="logloss", scale_pos_weight=100,
                                         random_state=RANDOM_STATE, n_jobs=-1)
    except:
        print("[WARN] XGBoost not installed — skipping XGB model.")
    return models

def tune_model(model, param_grid, X_train, y_train):
    search = RandomizedSearchCV(estimator=model, param_distributions=param_grid,
                                n_iter=20, cv=3, scoring="roc_auc",
                                n_jobs=-1, random_state=RANDOM_STATE)
    search.fit(X_train, y_train)
    return search.best_estimator_