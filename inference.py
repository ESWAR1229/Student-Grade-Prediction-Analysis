import pandas as pd
import joblib
import sys
import os
import numpy as np

# File paths
MODEL_FILE = 'decision_tree_model.joblib'
ENCODER_FILE = 'label_encoder.joblib'
FEATURES_FILE = 'features.joblib'

def predict_grades(input_data):
    """
    Predicts grades for the given input data.
    input_data: pandas DataFrame or path to Excel/CSV file.
    Returns: pandas DataFrame with predictions appended.
    """
    # Load model, encoder, and features
    try:
        clf = joblib.load(MODEL_FILE)
        le = joblib.load(ENCODER_FILE)
        feature_cols = joblib.load(FEATURES_FILE)
    except FileNotFoundError:
        return "Error: Model, encoder, or features file not found. Please train the model first."

    # Load data if it's a file path
    if isinstance(input_data, str):
        if input_data.endswith('.xlsx'):
            df = pd.read_excel(input_data)
        elif input_data.endswith('.csv'):
            df = pd.read_csv(input_data)
        else:
            return "Error: Unsupported file format. Please use .xlsx or .csv."
    elif isinstance(input_data, pd.DataFrame):
        df = input_data.copy()
    else:
        return "Error: Invalid input data format."

    # Clean column names
    df.columns = df.columns.str.strip()
    
    # Check if required columns exist
    missing_cols = [col for col in feature_cols if col not in df.columns]
    
    if missing_cols:
        return f"Error: Missing columns: {missing_cols}"
    
    # Select and order columns exactly as in training
    X = df[feature_cols]
    
    # Fill missing values (same as training - mean imputation)
    # Note: Ideally we should save the imputer too, but for now we use local mean
    X = X.fillna(X.mean()).fillna(0)
    
    # Predict
    try:
        y_pred_encoded = clf.predict(X)
        y_pred = le.inverse_transform(y_pred_encoded)
        
        # Append predictions
        df['PREDICTED_RESULT'] = y_pred
        
        # Drop the unused column from output if it exists
        if 'END TERM TEST (50)' in df.columns:
            df = df.drop(columns=['END TERM TEST (50)'])
            
        return df
    except Exception as e:
        return f"Error during prediction: {e}"

# if __name__ == "__main__":
#     # Test with the original dataset
#     test_file = 'DATASET_SANJIT SIR_DDDM 2 - Project.xlsx'
#     result = predict_grades(test_file)
#     if isinstance(result, pd.DataFrame):
#         print("Predictions successful!")
#         print(result[['PREDICTED_GRADE']].head())
#         result.to_csv('predictions.csv', index=False)
#         print("Predictions saved to predictions.csv")
#     else:
#         print(result)
