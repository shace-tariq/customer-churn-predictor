from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("model/churn_model.pkl")
columns = joblib.load("model/columns.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        file = request.files["file"]
        df = pd.read_csv(file)

        # Preprocess
        df = df.drop("customerID", axis=1, errors="ignore")
        df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

        df = pd.get_dummies(df)
        df = df.reindex(columns=columns, fill_value=0)

        preds = model.predict_proba(df)[:, 1]
        df["Churn_Probability"] = preds

        df.to_csv("static/result.csv", index=False)

        return render_template(
            "index.html",
            tables=[df.head().to_html(classes="data")]
        )

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
