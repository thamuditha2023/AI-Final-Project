import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# ── All subjects from CSV ─────────────────────────────────────────────────────
SUBJECTS = [
    "Mathematics", "Science", "English", "History", "ICT",
    "Physics", "Chemistry", "Biology", "Combined Mathematics",
    "Higher Mathematics", "Information Technology",
    "General English", "General Knowledge"
]

class AdaptiveLearningModel:
    def __init__(self):
        self.regressors = {}
        self.trained    = False

    def train(self, df):
        # Only train subjects that exist in the CSV
        available = [s for s in SUBJECTS if s in df.columns]

        for subject in available:
            feature_cols = [s for s in available if s != subject] + ["study_hours"]
            # Drop rows where this subject has NaN
            sub_df = df.dropna(subset=[subject])
            if len(sub_df) < 10:
                print(f"⚠️  {subject} — not enough data, skipping")
                continue

            X = sub_df[feature_cols].fillna(sub_df[feature_cols].mean()).values
            y = sub_df[subject].values

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42)

            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            mae = mean_absolute_error(y_test, model.predict(X_test))
            self.regressors[subject] = {
                "model":        model,
                "feature_cols": feature_cols,
            }
            print(f"✅ {subject} model trained | MAE: {mae:.2f}")

        self.trained       = True
        self.available     = available

    def predict_marks(self, marks_dict, study_hours):
        """
        marks_dict: {subject: mark} — user entered subjects only
        Returns predictions for those subjects
        """
        predictions = {}

        for subject, current_mark in marks_dict.items():
            if subject not in self.regressors:
                # No model for this subject — return current mark
                predictions[subject] = current_mark
                continue

            reg          = self.regressors[subject]
            feature_cols = reg["feature_cols"]

            # Build feature vector
            feat = []
            for col in feature_cols:
                if col == "study_hours":
                    feat.append(study_hours)
                elif col in marks_dict:
                    feat.append(marks_dict[col])
                else:
                    # Use average from training if col not in user input
                    feat.append(60)

            pred = reg["model"].predict([feat])[0]
            predictions[subject] = round(float(np.clip(pred, 0, 100)), 1)

        return predictions

    def get_weak_subjects(self, marks_dict):
        weak = []
        for subj, mark in marks_dict.items():
            if mark < 50:
                weak.append((subj, mark, "🔴 Critical"))
            elif mark < 65:
                weak.append((subj, mark, "🟡 Needs Attention"))
        return sorted(weak, key=lambda x: x[1])

    def get_performance_grade(self, avg):
        if avg >= 85: return "A", "🏆"
        elif avg >= 70: return "B", "⭐"
        elif avg >= 55: return "C", "📚"
        elif avg >= 40: return "D", "⚠️"
        else: return "F", "🔴"