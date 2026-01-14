from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

# Load dataset
data = pd.read_csv("placement_dataset.csv")
feature_names = ['cgpa', 'ssc_percentage', 'hsc_percentage', 'internships', 'projects', 'technical_skills', 'aptitude_score']
X = data[feature_names]
y = data['placed']

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
rf_model = RandomForestClassifier()
rf_model.fit(X_train, y_train)

@app.route("/", methods=['GET', 'POST'])
def index():
    return render_template("index.html", feature_names=feature_names)

@app.route("/predict", methods=['POST'])
def predict():
    # Collect student input
    student_data = {}
    input_values = []
    for col in feature_names:
        val = request.form.get(col)
        if val is None or val.strip() == '':
            val = 0
        input_values.append(float(val))
        student_data[col] = float(val)

    # Make prediction
    new_student = np.array(input_values).reshape(1, -1)
    pred_prob = rf_model.predict_proba(new_student)[0][1]
    pred = rf_model.predict(new_student)[0]

    prediction = "Placed" if pred == 1 else "Not Placed"
    probability = f"{pred_prob*100:.2f}%"

    # Suggestions
    improvements = []
    if pred == 0:
        if student_data['aptitude_score'] < 70:
            improvements.append("Improve aptitude score by at least 10 points")
        if student_data['internships'] < 1:
            improvements.append("Do 1 or more internships")
        if student_data['technical_skills'] < 3:
            improvements.append("Learn 1-2 more technical skills")

    return render_template("result.html",
                           prediction=prediction,
                           probability=probability,
                           student_data=student_data,
                           improvements=improvements)
    
if __name__ == "__main__":
    app.run(debug=True)
