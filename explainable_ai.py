
def explain_prediction(job_text, model, prediction):

    # Suspicious keyword explanations
    suspicious_keywords = {
        "registration fee": "Upfront registration fee requested",
        "processing fee": "Processing fee requested",
        "pay to apply": "Payment requested to apply",
        "guaranteed selection": "Guaranteed job selection promised",
        "no experience required": "No experience required for the job",
        "earn money fast": "Unusually quick earnings promised",
        "high salary": "Potentially unrealistic salary claim",
        "limited vacancies": "Urgency created through limited vacancies",
        "immediate joining": "Immediate joining claim should be verified"
    }

    text = job_text.lower()

    warnings = []

    for keyword, reason in suspicious_keywords.items():
        if keyword in text:
            warnings.append(reason)

    # Access the correct pipeline components
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    # Convert advertisement into TF-IDF features
    transformed_text = vectorizer.transform([job_text])

    feature_names = vectorizer.get_feature_names_out()
    coefficients = classifier.coef_[0]

    contributions = []

    for index in transformed_text.nonzero()[1]:

        word = feature_names[index]
        tfidf_value = transformed_text[0, index]

        if prediction == 1:
            contribution = tfidf_value * coefficients[index]
        else:
            contribution = tfidf_value * (-coefficients[index])

        if contribution > 0:
            contributions.append((word, contribution))

    contributions.sort(
        key=lambda item: item[1],
        reverse=True
    )

    explanation_terms = [
        word for word, value in contributions[:5]
    ]

    return warnings, explanation_terms
