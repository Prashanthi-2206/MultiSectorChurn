
import pandas as pd

files = {
    "BANK": "datasets/Bank Customer Churn Prediction.csv",
    "TELECOM": "datasets/WA_Fn-UseC_-Telco-Customer-Churn.csv",
    "ECOMMERCE": "datasets/E Commerce Customer Insights and Churn Dataset.csv"
}

for sector, path in files.items():

    df = pd.read_csv(path)

    print("\n" + "=" * 60)
    print(sector)
    print("=" * 60)

    if sector == "BANK":
        print("Churn distribution:")
        print(df["churn"].value_counts())
        print("\nChurn percentage:")
        print(df["churn"].value_counts(normalize=True) * 100)

    elif sector == "TELECOM":
        print("Churn distribution:")
        print(df["Churn"].value_counts())
        print("\nChurn percentage:")
        print(df["Churn"].value_counts(normalize=True) * 100)

        print("\nTotalCharges data type:")
        print(df["TotalCharges"].dtype)

        print("Blank TotalCharges:")
        print((df["TotalCharges"].astype(str).str.strip() == "").sum())

    elif sector == "ECOMMERCE":
        print("Subscription status:")
        print(df["subscription_status"].value_counts(dropna=False))

        print("\nCancellation count:")
        print(df["cancellations_count"].value_counts().head(10))

        print("\nUnique customers:")
        print(df["customer_id"].nunique())

        print("\nTotal records:")
        print(len(df))

        print("\nDuplicate customer records:")
        print(df["customer_id"].duplicated().sum())

        print("\nLast purchase dates:")
        print(df["last_purchase_date"].head(10))

        print("\nSubscription status by customer:")
        print(
            df.groupby("customer_id")["subscription_status"]
            .nunique()
            .value_counts()
        )
