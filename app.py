
from flask import Flask, render_template, request
import joblib
import sqlite3

from explainable_ai import explain_prediction

app = Flask(__name__)

# Load trained machine learning model
model = joblib.load("model/fake_job_model.pkl")


# Initialize database and create table
def initialize_database():

    connection = sqlite3.connect("job_detection.db")
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_text TEXT NOT NULL,
            result TEXT NOT NULL,
            score REAL NOT NULL
        )
    """)

    connection.commit()
    connection.close()


# Save prediction into database
def save_prediction(job_text, result, score):

    connection = sqlite3.connect("job_detection.db")
    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO prediction_history
        (job_text, result, score)
        VALUES (?, ?, ?)
    """, (job_text, result, score))

    connection.commit()
    connection.close()


# Home page
@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    result_class = ""
    score = None
    job_text = ""

    warnings = []
    explanation_terms = []

    if request.method == "POST":

        job_text = request.form.get("job_text", "").strip()

        if job_text:

            prediction = model.predict([job_text])[0]

            probabilities = model.predict_proba([job_text])[0]

            if prediction == 1:

                result = "Potentially Fraudulent Job"
                result_class = "fraud"
                score = round(probabilities[1] * 100, 2)

            else:

                result = "Likely Legitimate Job"
                result_class = "legitimate"
                score = round(probabilities[0] * 100, 2)

            # Explainable AI analysis
            warnings, explanation_terms = explain_prediction(
                job_text, model, prediction
            )

            # Save prediction
            save_prediction(job_text, result, score)

    return render_template(
        "index.html",
        result=result,
        result_class=result_class,
        score=score,
        job_text=job_text,
        warnings=warnings,
        explanation_terms=explanation_terms
    )


# Prediction history
@app.route("/history")
def history():

    connection = sqlite3.connect("job_detection.db")
    cursor = connection.cursor()

    cursor.execute("""
        SELECT * FROM prediction_history
        ORDER BY id DESC
    """)

    records = cursor.fetchall()

    connection.close()

    return render_template("history.html", records=records)


# Dashboard
@app.route("/dashboard")
def dashboard():

    connection = sqlite3.connect("job_detection.db")
    cursor = connection.cursor()

    cursor.execute("SELECT COUNT(*) FROM prediction_history")
    total = cursor.fetchone()[0]

    cursor.execute("""
        SELECT COUNT(*) FROM prediction_history
        WHERE result = 'Potentially Fraudulent Job'
    """)

    fraudulent = cursor.fetchone()[0]

    cursor.execute("""
        SELECT COUNT(*) FROM prediction_history
        WHERE result = 'Likely Legitimate Job'
    """)

    legitimate = cursor.fetchone()[0]

    connection.close()

    if total > 0:

        fraud_percentage = round((fraudulent / total) * 100, 2)
        legitimate_percentage = round((legitimate / total) * 100, 2)

    else:

        fraud_percentage = 0
        legitimate_percentage = 0

    return render_template(
        "dashboard.html",
        total=total,
        fraudulent=fraudulent,
        legitimate=legitimate,
        fraud_percentage=fraud_percentage,
        legitimate_percentage=legitimate_percentage
    )


# Create database when application starts
initialize_database()


if __name__ == "__main__":
    app.run(debug=True)
