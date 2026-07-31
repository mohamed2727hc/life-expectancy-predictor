import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import sys
import os
import joblib

# Set up module path to import Preprocessing
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from Preprocessing import run_preprocessing
from Preprocessing import splitting_data

def inference():
    # 1. Load the dataset
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, '..', 'Data', 'WHO.csv')
    print(f"Loading data from: {data_path}")
    data = pd.read_csv(data_path)
    
    # 2. Get X_test and y_test using the same splitting_data function
    X_train, X_test, y_train, y_test = run_preprocessing()

    # 3. Load the pre-trained best pipeline from the best_model.pkl
    model_path = os.path.join(base_dir, 'the_best_model.pkl')
    if not os.path.exists(model_path):
        # Check if it was saved in the parent directory or current directory
        model_path = 'the_best_model.pkl'
        
    print(f"Loading best model pipeline from: {model_path}")
    try:
        pipeline = joblib.load(model_path)
        print("Successfully loaded pipeline!")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
        
    # 4. Generate predictions on raw X_test (Pipeline handles all preprocessing!)
    print("Generating predictions...")
    predictions = pipeline.predict(X_test)
    
    # 5. Evaluate the loaded model on the test set to verify it works perfectly
    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    
    print("\n======================================")
    print("      LOADED MODEL EVALUATION")
    print("======================================")
    print(f"  Test R2 Score: {r2:.4f}")
    print(f"  Test MAE: {mae:.2f}")
    print(f"  Test RMSE: {rmse:.2f}")
    print("\nSample predictions (first 10):")
    print(predictions[:10])

if __name__ == "__main__":
    inference()