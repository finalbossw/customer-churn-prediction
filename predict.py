import argparse
import joblib
import pandas as pd

def main():
    parser = argparse.ArgumentParser(description="Score customers with the trained churn model.")
    parser.add_argument("--tenure", type=int, required=True, help="Customer tenure in months")
    parser.add_argument("--monthly-charges", type=float, required=True)
    parser.add_argument("--support-tickets", type=int, default=0)
    parser.add_argument("--contract", choices=["Month-to-month","One year","Two year"], default="Month-to-month")
    parser.add_argument("--internet", choices=["Fiber","DSL","None"], default="Fiber")
    parser.add_argument("--paperless", choices=["Yes","No"], default="Yes")
    args = parser.parse_args()
    model = joblib.load("models/churn_pipeline.joblib")
    row = pd.DataFrame([{
        "tenure_months":args.tenure, "monthly_charges":args.monthly_charges,
        "support_tickets":args.support_tickets, "contract":args.contract,
        "internet_service":args.internet, "paperless_billing":args.paperless
    }])
    score = model.predict_proba(row)[0,1]
    print(f"Estimated churn probability: {score:.1%}")
    print("Risk band:", "High" if score >= .65 else "Medium" if score >= .35 else "Low")

if __name__ == "__main__":
    main()
