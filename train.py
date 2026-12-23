from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

def make_data(n=2500, seed=17):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 73, n)
    monthly = rng.normal(68, 22, n).clip(15, 180)
    support = rng.poisson(1.4, n)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[.55,.27,.18])
    internet = rng.choice(["Fiber", "DSL", "None"], n, p=[.5,.35,.15])
    paperless = rng.choice(["Yes", "No"], n)
    logit = (-1.1 - .035*tenure + .018*monthly + .42*support
             + .9*(contract=="Month-to-month") - .45*(contract=="Two year")
             + .35*(internet=="Fiber") + .25*(paperless=="Yes"))
    probability = 1/(1+np.exp(-logit))
    churn = rng.binomial(1, probability)
    return pd.DataFrame({"tenure_months":tenure, "monthly_charges":monthly.round(2),
        "support_tickets":support, "contract":contract, "internet_service":internet,
        "paperless_billing":paperless, "churn":churn})

def main():
    Path("data").mkdir(exist_ok=True)
    df = make_data()
    df.to_csv("data/customers.csv", index=False)
    X, y = df.drop(columns="churn"), df.churn
    numeric = ["tenure_months","monthly_charges","support_tickets"]
    categorical = ["contract","internet_service","paperless_billing"]
    prep = ColumnTransformer([
        ("num", Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]), categorical)
    ])
    model = Pipeline([("prep",prep),("classifier",RandomForestClassifier(
        n_estimators=350, min_samples_leaf=3, class_weight="balanced", random_state=17))])
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=.25,random_state=17,stratify=y)
    model.fit(X_train,y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:,1]
    print(classification_report(y_test,pred,zero_division=0))
    print("ROC-AUC:", round(roc_auc_score(y_test,proba),3))
    print("Confusion matrix:\\n", confusion_matrix(y_test,pred))
    Path("models").mkdir(exist_ok=True)
    joblib.dump(model,"models/churn_pipeline.joblib")
    print("Saved models/churn_pipeline.joblib")

if __name__ == "__main__":
    main()
