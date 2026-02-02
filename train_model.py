import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# File paths
DATA_FILE = 'DATASET_SANJIT SIR_DDDM 2 - Project.xlsx'
MODEL_FILE = 'decision_tree_model.joblib'
ENCODER_FILE = 'label_encoder.joblib'
FEATURES_FILE = 'features.joblib'

def train_model():
    print("Loading data...")
    try:
        df = pd.read_excel(DATA_FILE)
    except FileNotFoundError:
        print(f"Error: File {DATA_FILE} not found.")
        return

    # 1) Clean column names (strip whitespace)
    df.columns = df.columns.str.strip()
    print("Columns after strip:", df.columns.tolist())

    # 2) Build pass/fail target from GRADE
    raw_grade_col = 'GRADE'  # after strip it should be 'GRADE'
    if raw_grade_col not in df.columns:
        print(f"Error: Column '{raw_grade_col}' not found.")
        return

    # Drop rows with missing grade
    df = df.dropna(subset=[raw_grade_col])

    # Normalize grade text then map to pass/fail
    df[raw_grade_col] = df[raw_grade_col].astype(str).str.strip().str.upper()
    df['Result'] = df[raw_grade_col].apply(
        lambda g: 'fail' if g == 'R' else 'pass'
    )
    target_col = 'Result'

    # 3) Select features (drop GRADE + Result + END TERM TEST (50) as requested)
    drop_cols = [raw_grade_col, target_col]
    end_term_col = 'END TERM TEST (50)'
    if end_term_col in df.columns:
        drop_cols.append(end_term_col)
    else:
        print(f"Warning: '{end_term_col}' not found, not dropping it.")

    # Candidate features: everything except drop_cols
    feature_cols = [c for c in df.columns if c not in drop_cols]

    # Keep only numeric features (safe for tree & imputing means)
    df_features = df[feature_cols].select_dtypes(include=[np.number])
    feature_cols = df_features.columns.tolist()

    print(f"Numeric features used: {feature_cols}")
    print(f"Target: {target_col}")

    X = df_features
    y = df[target_col]

    # 4) Handle missing values in features
    X = X.fillna(X.mean())

    # 5) Encode target (pass/fail → 0/1 or similar)
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # 6) Stratified Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )

    print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

    # 7) Decision Tree with conservative hyperparameters (to avoid overfitting)
    print("Training Decision Tree Classifier with Grid Search (no augmentation)...")

    param_grid = {
        'criterion': ['gini', 'entropy'],
        'max_depth': [2, 3, 4, 5, 6, 8],
        'min_samples_split': [2, 5, 10, 20],
        'min_samples_leaf': [1, 2, 4, 8],
        'max_features': [None, 'sqrt', 'log2']
    }

    base_dt = DecisionTreeClassifier(
        random_state=42,
        class_weight='balanced'  # handle pass/fail imbalance if any
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        estimator=base_dt,
        param_grid=param_grid,
        cv=cv,
        scoring='accuracy',      # you can switch to 'f1_macro' if needed
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)
    best_clf = grid_search.best_estimator_

    print(f"Best parameters: {grid_search.best_params_}")

    # 8) Evaluation
    y_pred = best_clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print("Accuracy:", acc)
    print("\nClassification Report:\n",
          classification_report(y_test, y_pred, target_names=le.classes_))

    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

    # Save metrics
    with open("accuracy.txt", "w") as f:
        f.write(f"Accuracy: {acc}\n")
        f.write(f"Best params: {grid_search.best_params_}\n")

    # 9) Save model, encoder, and feature list
    print("Saving model, encoder, and feature list...")
    joblib.dump(best_clf, MODEL_FILE)
    joblib.dump(le, ENCODER_FILE)
    joblib.dump(feature_cols, FEATURES_FILE)
    print("Done.")

if __name__ == "__main__":
    try:
        train_model()
    except Exception as e:
        import traceback
        with open("error_log.txt", "w") as f:
            f.write(traceback.format_exc())
        print("An error occurred. Check error_log.txt")
