import joblib
import os
try:
    from TrainModel.train_model import results_final
except ImportError:
    from train_model import results_final

def take_best_model_and_save(results,trained_pipelines):
    """
    Finds the best model from the evaluation results and saves its trained pipeline to disk.
    
    This function is automatically called at the end of training by `train_model.py`.
    It should not be called without arguments because the 'results' and 'trained_pipelines'
    are dynamically created during training and must be passed as arguments.
    """
    print("\n======================================")
    print("Taking best model and saving it...")
    print("======================================")
    
    # Find the best model name based on CV Mean R2
    the_best_model_name = max(results, key=lambda k: results[k]['CV Mean R2'])
    print(f"Best model: {the_best_model_name}")
    print(f"Best model metrics: {results[the_best_model_name]}")
    
    # Retrieve the already fitted pipeline (no retraining required!)
    the_best_pipeline = trained_pipelines[the_best_model_name]
    
    # Save the end-to-end pipeline (preprocessing + model) so it's fully ready for inference
    base_dir = os.path.dirname(os.path.abspath(__file__))
    # 1. Save as best_model.pkl (used by Inference.py)
    model_path_inf = os.path.join(base_dir, 'the_best_model.pkl')
    joblib.dump(the_best_pipeline, model_path_inf)
    print("Model saved at:", model_path_inf)    

if __name__ == "__main__":
    results, trained_pipelines = results_final()
    take_best_model_and_save(results, trained_pipelines)