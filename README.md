# VitalPath – AI-Powered Personalized Health & Fitness Recommendation System
Setup: `pip install -r requirements.txt` then `python app.py` and open http://127.0.0.1:5000

Module map: 1 Registration (app.py /register, BMI in ml.py) · 2 Preprocessing (ml.preprocess) · 3 AI analysis (RandomForest, ml.analyse) ·
4 Recommendations (ml.recommend) · 5 Progress tracking (/log, /chart) · 6 Recommendation update (adaptive rules in ml.recommend) · 7 Reports (/report, ml.report)
To use MySQL, replace the sqlite3 connection in app.py. Not medical advice.

## Model evaluation
`python evaluate.py` tests the Random Forest on 500 held-out synthetic profiles and writes accuracy, precision, recall, F1,
the confusion matrix, feature-importance and class-distribution graphs to `evaluation/`.
Note: labels come from a rule, so scores show the model reproduces that rule, not real-world plan quality.
