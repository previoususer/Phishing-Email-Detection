from flask import Flask, request, render_template_string
import joblib

app = Flask(__name__)

model = joblib.load("phishing_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

HTML = """
<!DOCTYPE html>
<html>
<head>
<title>Phishing Email Detector</title>
</head>
<body>
<h2>Phishing Email Detection Model</h2>

<form method="POST">
<textarea name="email" rows="6" cols="60" placeholder="Paste email text here"></textarea><br><br>
<input type="submit" value="Check Email">
</form>

{% if result %}
<h3>{{ result }}</h3>
{% endif %}

</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    result = ""

    if request.method == "POST":
        email = request.form["email"]

        transformed = vectorizer.transform([email])
        prediction = model.predict(transformed)[0]

        if prediction == "phishing":
            result = "⚠️ Phishing Email Detected"
        else:
            result = "✅ Safe Email"

    return render_template_string(HTML, result=result)

if __name__ == "__main__":
    app.run(debug=True)