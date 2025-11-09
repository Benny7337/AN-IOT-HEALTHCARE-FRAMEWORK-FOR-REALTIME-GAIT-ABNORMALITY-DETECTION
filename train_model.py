# train_model.py
"""
Train a small classifier from data/features_labels.csv and save the model to output/gait_model.pkl

Expected CSV columns:
video,mean_step_length_cm,std_step_length_cm,mean_stride_time_s,cadence_spm,label
"""

import os
import sys
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

CSV_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'features_labels.csv')
MODEL_OUT = os.path.join(os.path.dirname(__file__), '..', 'output', 'gait_model.pkl')

def load_data(csv_path=CSV_PATH):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    # drop rows with NaNs in the expected columns
    expected_cols = ['mean_step_length_cm','std_step_length_cm','mean_stride_time_s','cadence_spm','label']
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing expected columns: {missing}")
    df = df.dropna(subset=expected_cols)
    return df

def train(df):
    X = df[['mean_step_length_cm','std_step_length_cm','mean_stride_time_s','cadence_spm']].astype(float)
    y = df['label'].astype(str)
    # Basic checks
    if len(df) < 4:
        raise ValueError("Not enough samples to train (need at least 4 rows). Collect more videos and run process_video.py to append features.")
    if y.nunique() < 2:
        raise ValueError(f"Need at least 2 classes to train (found {y.nunique()}). Add labeled samples for another class (e.g., 'abnormal').")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    print("\n===== Classification Report =====\n")
    print(classification_report(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    # Save model
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    joblib.dump(clf, MODEL_OUT)
    print(f"\nModel saved to: {MODEL_OUT}")
    return clf

def main():
    try:
        df = load_data()
    except Exception as e:
        print("Error loading CSV:", e)
        sys.exit(1)

    try:
        train(df)
    except Exception as e:
        print("Error during training:", e)
        sys.exit(1)

if __name__ == "__main__":
    main()
