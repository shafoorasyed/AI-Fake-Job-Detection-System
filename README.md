
# AI-Based Fake Job Detection System

## Project Overview
The AI-Based Fake Job Detection System is a machine learning application designed to identify potentially fraudulent job and internship advertisements.

Users can paste job advertisements into the web application and receive a prediction along with suspicious keyword analysis and explainable AI insights.

## Features
- Fake job and internship advertisement detection.
- Machine Learning classification using TF-IDF and Logistic Regression.
- Model-estimated prediction score.
- Suspicious keyword analysis.
- Explainable AI using model feature contributions.
- Prediction history using SQLite database.
- Dashboard with prediction statistics.
- User-friendly Flask web application.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Flask
- SQLite
- HTML
- CSS
- JavaScript
- Joblib

## Project Structure
```text
AI-Fake-Job-Detection-System/
│
├── model/
├── templates/
├── static/
├── app.py
├── database.py
├── explainable_ai.py
├── inspect_data.py
├── test_model.py
├── train_model.py
├── README.md
└── .gitignore
```

## Installation and Execution

### 1. Clone the repository
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder
```bash
cd AI-Fake-Job-Detection-System
```

### 3. Create a virtual environment
```bash
python -m venv venv
```

### 4. Activate the environment

Windows PowerShell:
```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install required libraries
```bash
pip install pandas numpy scikit-learn flask joblib
```

### 6. Dataset
Download the Employment Scam Aegean Dataset and place the CSV file at:

```text
dataset/jobs.csv
```

### 7. Train the model (optional)
```bash
python train_model.py
```

### 8. Create the database
```bash
python database.py
```

### 9. Run the application
```bash
python app.py
```

Open your browser and visit:

http://127.0.0.1:5000

## Explainable AI
The system displays influential terms from the trained Logistic Regression model to help users understand which words contributed towards the predicted class.

It also identifies predefined suspicious phrases using keyword matching.

## Disclaimer
The system provides automated predictions and warning indicators. Its results are not proof that a job advertisement is fraudulent or legitimate. Users should independently verify employers and job offers.

## Author
Syed Shafoora

B.Tech - Computer Science and Engineering
