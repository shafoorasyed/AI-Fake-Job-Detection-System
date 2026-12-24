import joblib

# Load the trained model
model = joblib.load("model/fake_job_model.pkl")

print("FAKE JOB DETECTION SYSTEM")
print("-------------------------")

# Get job advertisement
job_text = input("\nPaste the job advertisement here:\n")

# Predict
prediction = model.predict([job_text])[0]
probabilities = model.predict_proba([job_text])[0]

print("\n----- DETECTION RESULT -----")

if prediction == 1:
    print("Result: Potentially Fraudulent Job")
    print("Model fraud score:", round(probabilities[1] * 100, 2), "%")
else:
    print("Result: Likely Legitimate Job")
    print("Model legitimate score:", round(probabilities[0] * 100, 2), "%")

print("\nNote: This is an automated prediction, not proof of fraud.")