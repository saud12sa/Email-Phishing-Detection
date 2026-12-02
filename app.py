
from flask import Flask, render_template, request
import joblib
import os
import re
import json
from groq import Groq

app = Flask(__name__)

model = joblib.load("phishing_model.pkl")


def contains_arabic(text):
    return bool(re.search(r"[\u0600-\u06FF]", text))


def analyze_arabic_email(email_text):
    api_key = os.environ.get("GROQ_API_KEY")

    if not api_key:
        raise ValueError("Groq API key is not configured.")

    client = Groq(api_key=api_key)

    prompt = f"""
You are an expert email cybersecurity analyst.

Classify the following Arabic email as Phishing or Legitimate.

Analyze the full context, not individual words.

PHISHING indicators:
- Requests for passwords, OTP codes, banking details,
  or sensitive personal information.
- Suspicious links or impersonation of banks or authorities.
- Threats of account closure or loss of service.
- Suspicious payment or money transfer requests.
- Clear attempts to deceive or manipulate the recipient.

LEGITIMATE indicators:
- Normal university announcements and academic reminders.
- Meeting and lecture schedules.
- Project deadlines and administrative notifications.
- Normal professional communication.
- Messages that do not request sensitive information
  or contain suspicious links.

IMPORTANT RULES:
- Formal language alone does NOT indicate phishing.
- Words such as "please", "reminder", "deadline",
  "complete requirements", and "contact the supervisor"
  are NOT phishing indicators by themselves.
- A normal deadline is not automatically a threat.
- Do not invent suspicious links or requests that are
  not present in the email.
- Do not classify a message as phishing without
  identifiable evidence.
- If no clear phishing indicators exist, classify it
  as Legitimate.
- Evaluate the entire message and its context.

Return ONLY valid JSON:
{{
    "classification": "Phishing" or "Legitimate",
    "confidence": 0 to 100,
    "reasons": ["brief reason in Arabic"]
}}

Email:
<email>
{email_text}
</email>
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0
    )

    content = response.choices[0].message.content.strip()

    content = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        content,
        flags=re.IGNORECASE
    )

    data = json.loads(content)

    classification = data.get("classification")

    if classification not in ["Phishing", "Legitimate"]:
        raise ValueError("Invalid classification returned by Groq.")

    confidence = max(
        0, min(100, float(data.get("confidence", 0)))
    )

    reasons = data.get("reasons", [])

    if not isinstance(reasons, list):
        reasons = []

    return classification, confidence, reasons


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
            try:
                if contains_arabic(email_text):

                    prediction, confidence, reasons = (
                        analyze_arabic_email(email_text)
                    )

                    if prediction == "Phishing":
                        result = "Phishing"
                        phishing_probability = round(confidence, 2)
                        legitimate_probability = round(
                            100 - confidence, 2
                        )
                    else:
                        result = "Legitimate"
                        legitimate_probability = round(confidence, 2)
                        phishing_probability = round(
                            100 - confidence, 2
                        )

                    message = (
                        "AI Analysis: " + "; ".join(reasons)
                        if reasons
                        else "The email was analyzed by Groq AI."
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

            except Exception as error:
                print("Analysis error:", error)

                result = "Error"
                message = (
                    "The email could not be analyzed. "
                    "Please check the API configuration and try again."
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
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
