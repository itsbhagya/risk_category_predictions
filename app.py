from flask import Flask, request, render_template_string
import pickle
import numpy as np

app = Flask(__name__)

# =========================
# Load Model
# =========================
with open("LogisticRegression.pkl", "rb") as file:
    model = pickle.load(file)


# =========================
# HTML + CSS
# =========================
HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">

    <title>Prediction App</title>

    <style>

        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
            font-family: Arial, sans-serif;
        }

        body {
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            background: linear-gradient(135deg, #667eea, #764ba2);
            padding: 20px;
        }

        .container {
            width: 100%;
            max-width: 650px;
            background: rgba(255,255,255,0.95);
            padding: 40px;
            border-radius: 25px;
            box-shadow: 0 20px 50px rgba(0,0,0,0.25);
        }

        .title {
            text-align: center;
            margin-bottom: 10px;
            color: #333;
            font-size: 32px;
            font-weight: 700;
        }

        .subtitle {
            text-align: center;
            color: #777;
            margin-bottom: 30px;
        }

        .form-group {
            margin-bottom: 20px;
        }

        label {
            display: block;
            margin-bottom: 8px;
            color: #333;
            font-weight: 600;
        }

        input {
            width: 100%;
            padding: 14px;
            border: 2px solid #ddd;
            border-radius: 12px;
            font-size: 16px;
            outline: none;
            transition: 0.3s;
        }

        input:focus {
            border-color: #667eea;
            box-shadow: 0 0 10px rgba(102,126,234,0.2);
        }

        .predict-btn {
            width: 100%;
            padding: 16px;
            border: none;
            border-radius: 12px;
            background: linear-gradient(135deg, #667eea, #764ba2);
            color: white;
            font-size: 18px;
            font-weight: bold;
            cursor: pointer;
            transition: 0.3s;
        }

        .predict-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(102,126,234,0.35);
        }

        .result {
            margin-top: 25px;
            padding: 20px;
            border-radius: 15px;
            text-align: center;
            background: #f1f5ff;
            color: #333;
            font-size: 22px;
            font-weight: bold;
        }

        .emoji {
            font-size: 35px;
            display: block;
            margin-bottom: 10px;
        }

        .footer {
            text-align: center;
            margin-top: 25px;
            color: #999;
            font-size: 13px;
        }

    </style>
</head>

<body>

<div class="container">

    <h1 class="title">🤖 Prediction System</h1>

    <p class="subtitle">
        Enter the required details and get your prediction
    </p>

    <form method="POST">

        <!-- Replace these fields according to your model -->

        <div class="form-group">
            <label>Feature 1</label>
            <input
                type="number"
                step="any"
                name="feature1"
                placeholder="Enter Feature 1"
                required>
        </div>

        <div class="form-group">
            <label>Feature 2</label>
            <input
                type="number"
                step="any"
                name="feature2"
                placeholder="Enter Feature 2"
                required>
        </div>

        <div class="form-group">
            <label>Feature 3</label>
            <input
                type="number"
                step="any"
                name="feature3"
                placeholder="Enter Feature 3"
                required>
        </div>

        <button class="predict-btn" type="submit">
            🔮 Predict
        </button>

    </form>

    {% if prediction %}
    <div class="result">
        <span class="emoji">🎉</span>
        Prediction: {{ prediction }}
    </div>
    {% endif %}

    <div class="footer">
        Machine Learning Prediction App • Flask
    </div>

</div>

</body>
</html>
"""


# =========================
# Flask Route
# =========================

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None

    if request.method == "POST":

        try:

            feature1 = float(request.form["feature1"])
            feature2 = float(request.form["feature2"])
            feature3 = float(request.form["feature3"])

            # Input data
            input_data = np.array([
                feature1,
                feature2,
                feature3
            ]).reshape(1, -1)

            # Prediction
            result = model.predict(input_data)

            prediction = result[0]

        except Exception as e:

            prediction = f"Error: {str(e)}"

    return render_template_string(
        HTML,
        prediction=prediction
    )


# =========================
# Run App
# =========================

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
