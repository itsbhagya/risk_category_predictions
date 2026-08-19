from flask import Flask, request, render_template_string
import pickle
import numpy as np
import os

app = Flask(__name__)

# ============================================================
# LOAD MODEL
# ============================================================

MODEL_PATH = "model.pkl"

try:
    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)
    MODEL_LOADED = True
    MODEL_ERROR = ""
except Exception as e:
    model = None
    MODEL_LOADED = False
    MODEL_ERROR = str(e)


# ============================================================
# HTML + CSS + JAVASCRIPT
# Everything is inside app.py
# ============================================================

HTML = """
<!DOCTYPE html>
<html lang="en">

<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">

    <title>Rocket Prediction AI</title>

    <style>

        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
            font-family: "Segoe UI", Arial, sans-serif;
        }

        body {
            min-height: 100vh;
            background:
                radial-gradient(circle at top left, #ff512f 0%, transparent 30%),
                radial-gradient(circle at bottom right, #dd2476 0%, transparent 30%),
                linear-gradient(135deg, #080808, #160b12, #090909);

            color: white;
            overflow-x: hidden;
        }

        /* Background stars */

        .stars {
            position: fixed;
            inset: 0;
            pointer-events: none;
            z-index: 0;
        }

        .stars span {
            position: absolute;
            width: 3px;
            height: 3px;
            background: white;
            border-radius: 50%;
            opacity: 0.7;
            animation: twinkle 2s infinite alternate;
        }

        .stars span:nth-child(1) { left: 10%; top: 15%; }
        .stars span:nth-child(2) { left: 20%; top: 70%; }
        .stars span:nth-child(3) { left: 35%; top: 25%; }
        .stars span:nth-child(4) { left: 50%; top: 80%; }
        .stars span:nth-child(5) { left: 65%; top: 15%; }
        .stars span:nth-child(6) { left: 80%; top: 45%; }
        .stars span:nth-child(7) { left: 90%; top: 75%; }
        .stars span:nth-child(8) { left: 45%; top: 50%; }

        @keyframes twinkle {
            from { opacity: 0.2; transform: scale(0.7); }
            to { opacity: 1; transform: scale(1.4); }
        }


        /* Main container */

        .container {
            position: relative;
            z-index: 2;

            width: 92%;
            max-width: 950px;
            margin: auto;
            padding: 40px 0;
        }


        /* Header */

        .header {
            text-align: center;
            margin-bottom: 30px;
        }

        .rocket-icon {
            font-size: 65px;
            display: inline-block;

            filter:
                drop-shadow(0 0 10px #ff512f)
                drop-shadow(0 0 25px #ff512f);

            animation: rocketFloat 2s ease-in-out infinite;
        }

        @keyframes rocketFloat {
            0%, 100% {
                transform: translateY(0) rotate(-5deg);
            }

            50% {
                transform: translateY(-12px) rotate(5deg);
            }
        }

        h1 {
            font-size: 42px;
            margin-top: 10px;

            background: linear-gradient(
                90deg,
                #ff512f,
                #ff9966,
                #dd2476
            );

            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;

            font-weight: 800;
        }

        .subtitle {
            color: #cfcfcf;
            margin-top: 8px;
            font-size: 16px;
        }


        /* Card */

        .card {
            background: rgba(255, 255, 255, 0.07);
            border: 1px solid rgba(255, 255, 255, 0.15);

            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);

            border-radius: 25px;
            padding: 35px;

            box-shadow:
                0 20px 60px rgba(0,0,0,0.5),
                inset 0 0 30px rgba(255,255,255,0.02);
        }


        .section-title {
            font-size: 20px;
            margin-bottom: 22px;
            color: #ff9966;
        }


        /* Form */

        .form-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 20px;
        }

        .input-box {
            position: relative;
        }

        label {
            display: block;
            margin-bottom: 8px;
            color: #eeeeee;
            font-size: 14px;
            font-weight: 600;
        }

        input {
            width: 100%;
            padding: 14px 16px;

            border-radius: 12px;
            border: 1px solid rgba(255,255,255,0.18);

            background: rgba(0,0,0,0.35);
            color: white;

            outline: none;
            font-size: 15px;

            transition: 0.3s;
        }

        input:focus {
            border-color: #ff512f;

            box-shadow:
                0 0 0 3px rgba(255,81,47,0.15),
                0 0 20px rgba(255,81,47,0.15);
        }


        /* Predict Button */

        .button-container {
            margin-top: 30px;
            text-align: center;
            position: relative;
        }

        .predict-btn {
            position: relative;

            padding: 16px 50px;

            border: none;
            border-radius: 50px;

            color: white;
            font-size: 17px;
            font-weight: 700;

            cursor: pointer;

            background:
                linear-gradient(
                    90deg,
                    #ff512f,
                    #dd2476
                );

            box-shadow:
                0 0 15px rgba(255,81,47,0.5),
                0 10px 30px rgba(0,0,0,0.4);

            transition: 0.3s;

            overflow: visible;
        }

        .predict-btn:hover {
            transform: translateY(-3px) scale(1.03);

            box-shadow:
                0 0 25px rgba(255,81,47,0.8),
                0 15px 40px rgba(0,0,0,0.5);
        }

        .predict-btn:active {
            transform: scale(0.96);
        }


        /* Rocket bubbles */

        .bubble {
            position: absolute;

            width: 12px;
            height: 12px;

            border-radius: 50%;

            background:
                radial-gradient(
                    circle at 30% 30%,
                    #ffffff,
                    #ff9966 40%,
                    #ff512f
                );

            pointer-events: none;

            animation: bubbleFly 1.3s ease-out forwards;
        }

        @keyframes bubbleFly {

            0% {
                transform:
                    translate(0, 0)
                    scale(0.3);

                opacity: 1;
            }

            100% {
                transform:
                    translate(
                        var(--x),
                        var(--y)
                    )
                    scale(1.4);

                opacity: 0;
            }
        }


        /* Result */

        .result {
            margin-top: 30px;

            padding: 25px;

            text-align: center;

            border-radius: 18px;

            background:
                linear-gradient(
                    135deg,
                    rgba(255,81,47,0.15),
                    rgba(221,36,118,0.12)
                );

            border: 1px solid rgba(255,153,102,0.3);

            animation: resultAppear 0.6s ease;
        }

        @keyframes resultAppear {

            from {
                opacity: 0;
                transform: translateY(15px) scale(0.95);
            }

            to {
                opacity: 1;
                transform: translateY(0) scale(1);
            }
        }

        .result-icon {
            font-size: 45px;
        }

        .result h2 {
            margin-top: 8px;
            color: #ff9966;
        }

        .result p {
            margin-top: 8px;
            color: #ddd;
        }


        /* Error */

        .error {
            margin-top: 20px;
            padding: 15px;

            border-radius: 12px;

            background: rgba(255,0,0,0.12);
            border: 1px solid rgba(255,80,80,0.3);

            color: #ffaaaa;

            text-align: center;
        }


        /* Footer */

        footer {
            text-align: center;
            margin-top: 25px;
            color: #777;
            font-size: 13px;
        }


        /* Responsive */

        @media(max-width: 700px) {

            h1 {
                font-size: 32px;
            }

            .form-grid {
                grid-template-columns: 1fr;
            }

            .card {
                padding: 22px;
            }

            .predict-btn {
                width: 100%;
            }
        }

    </style>
</head>


<body>

    <div class="stars">
        <span></span>
        <span></span>
        <span></span>
        <span></span>
        <span></span>
        <span></span>
        <span></span>
        <span></span>
    </div>


    <div class="container">

        <div class="header">

            <div class="rocket-icon">
                🚀
            </div>

            <h1>Rocket Prediction AI</h1>

            <p class="subtitle">
                Machine Learning Prediction System
            </p>

        </div>


        <div class="card">

            <h3 class="section-title">
                🚀 Enter Prediction Details
            </h3>


            <form method="POST" id="predictionForm">

                <div class="form-grid">

                    <div class="input-box">

                        <label>Feature 1</label>

                        <input
                            type="number"
                            step="any"
                            name="feature1"
                            placeholder="Enter Feature 1"
                            required
                        >

                    </div>


                    <div class="input-box">

                        <label>Feature 2</label>

                        <input
                            type="number"
                            step="any"
                            name="feature2"
                            placeholder="Enter Feature 2"
                            required
                        >

                    </div>


                    <div class="input-box">

                        <label>Feature 3</label>

                        <input
                            type="number"
                            step="any"
                            name="feature3"
                            placeholder="Enter Feature 3"
                            required
                        >

                    </div>


                    <div class="input-box">

                        <label>Feature 4</label>

                        <input
                            type="number"
                            step="any"
                            name="feature4"
                            placeholder="Enter Feature 4"
                            required
                        >

                    </div>

                </div>


                <div class="button-container">

                    <button
                        type="submit"
                        class="predict-btn"
                        id="predictButton"
                    >
                        🚀 Predict
                    </button>

                </div>

            </form>


            {% if prediction is not none %}

            <div class="result">

                <div class="result-icon">
                    🚀
                </div>

                <h2>
                    Prediction: {{ prediction }}
                </h2>

                {% if probability %}
                <p>
                    Confidence: {{ probability }}%
                </p>
                {% endif %}

            </div>

            {% endif %}


            {% if error %}

            <div class="error">
                ⚠️ {{ error }}
            </div>

            {% endif %}

        </div>


        <footer>
            Powered by Flask + Scikit-learn 🚀
        </footer>

    </div>


    <script>

        const button =
            document.getElementById("predictButton");

        const form =
            document.getElementById("predictionForm");


        form.addEventListener("submit", function(event) {

            /*
                Create rocket bubbles when
                Predict button is clicked.
            */

            for(let i = 0; i < 25; i++) {

                const bubble =
                    document.createElement("span");

                bubble.classList.add("bubble");


                const x =
                    (Math.random() - 0.5) * 260;

                const y =
                    -Math.random() * 180 - 30;


                bubble.style.setProperty(
                    "--x",
                    x + "px"
                );

                bubble.style.setProperty(
                    "--y",
                    y + "px"
                );


                button.appendChild(bubble);


                setTimeout(() => {
                    bubble.remove();
                }, 1400);
            }

        });

    </script>

</body>

</html>
"""


# ============================================================
# FLASK ROUTE
# ============================================================

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    probability = None
    error = None

    if request.method == "POST":

        try:

            # --------------------------------------------
            # Get user input
            # --------------------------------------------

            feature1 = float(request.form["feature1"])
            feature2 = float(request.form["feature2"])
            feature3 = float(request.form["feature3"])
            feature4 = float(request.form["feature4"])


            # --------------------------------------------
            # Check model
            # --------------------------------------------

            if not MODEL_LOADED:

                raise Exception(
                    "model.pkl could not be loaded."
                )


            # --------------------------------------------
            # Create input array
            # --------------------------------------------

            input_data = np.array([
                [
                    feature1,
                    feature2,
                    feature3,
                    feature4
                ]
            ])


            # --------------------------------------------
            # Prediction
            # --------------------------------------------

            prediction = model.predict(input_data)[0]


            # --------------------------------------------
            # Probability
            # --------------------------------------------

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(input_data)

                probability = round(
                    float(np.max(probabilities)) * 100,
                    2
                )


        except Exception as e:

            error = (
                "Prediction Error: "
                + str(e)
            )


    return render_template_string(
        HTML,
        prediction=prediction,
        probability=probability,
        error=error
    )


# ============================================================
# RENDER START
# ============================================================

if __name__ == "__main__":

    port = int(
        os.environ.get(
            "PORT",
            5000
        )
    )

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
