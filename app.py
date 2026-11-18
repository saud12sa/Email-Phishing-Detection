
from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load the trained machine learning model
model = joblib.load("phishing_model.pkl")


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    message = None
    email_text = ""

    phishing_probability = None
    legitimate_probability = None

    if request.method == "POST":
        email_text = request.form.get("email_text", "").strip()

        if not email_text:
            result = "Error"
            message = "Please enter an email message."

        elif len(email_text.split()) < 5:
            result = "Insufficient Information"
            message = (
                "This message is too short for reliable analysis. "
                "Please provide more email content."
            )

        else:
            prediction = int(model.predict([email_text])[0])

            probabilities = model.predict_proba([email_text])[0]
            classes = list(model.classes_)

            phishing_probability = round(
                float(probabilities[classes.index(1)]) * 100, 2
            )

            legitimate_probability = round(
                float(probabilities[classes.index(0)]) * 100, 2
            )

            if prediction == 1:
                result = "Phishing"
                message = (
                    "Warning! This email may contain phishing content. "
                    "Be careful with suspicious links and requests "
                    "for passwords or personal information."
                )
            else:
                result = "Legitimate"
                message = (
                    "This email appears legitimate based on the model's "
                    "analysis. Always verify the sender before opening links."
                )

    return render_template(
        "index.html",
        result=result,
        message=message,
        email_text=email_text,
        phishing_probability=phishing_probability,
        legitimate_probability=legitimate_probability
    )


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
