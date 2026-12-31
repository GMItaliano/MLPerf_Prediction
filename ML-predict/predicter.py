import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from typing import Tuple, Iterable, Dict, Any

# Regressor versions
from sklearn.ensemble import (
    AdaBoostRegressor, BaggingRegressor, ExtraTreesRegressor,
    RandomForestRegressor, GradientBoostingRegressor,
    HistGradientBoostingRegressor, VotingRegressor, StackingRegressor
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import GroupKFold

from dataset.create_dataset import dataset_inp2out


from logger_setup import get_logger

logger = get_logger(__name__)

MODELS_PATH = "saved_models"

def _all_models(model_type: str = 'all'):
    """
    Returns a dict of regression pipelines for continuous performance degradation.
    
    Tree-based models use relaxed hyperparameters (min_samples_leaf=1, max_depth=None)
    to enable learning on small datasets where strict constraints would force
    constant predictions. No scaling for tree models as they handle mixed features well.
    
    model_type can be:
        - 'all'  : return all below
        - 'fast' : lighter models for quick iteration
        - 'trees': tree/ensemble-only set
    """
    models = {
        "AdaBoostR": Pipeline([
            ("scaler", RobustScaler()),
            ("model", AdaBoostRegressor(n_estimators=300, random_state=42))
        ]),
        "BaggingR": Pipeline([
            ("scaler", RobustScaler()),
            ("model", BaggingRegressor(n_estimators=200, random_state=42))
        ]),
        "ExtraTreesR": Pipeline([
            ("model", ExtraTreesRegressor(
                n_estimators=600, max_depth=None, min_samples_leaf=1,
                max_features="sqrt", random_state=42, n_jobs=-1, bootstrap=False
            ))
        ]),
        "RandomForestR": Pipeline([
            ("model", RandomForestRegressor(
                n_estimators=600, max_depth=None, min_samples_leaf=1,
                max_features="sqrt", random_state=42, n_jobs=-1
            ))
        ]),
        "GBR": Pipeline([
            ("model", GradientBoostingRegressor(
                n_estimators=1200, learning_rate=0.1, max_depth=3, random_state=42
            ))
        ]),
        "HGBR": Pipeline([
            ("model", HistGradientBoostingRegressor(
                max_iter=1200, 
                learning_rate=0.1,  # Increased learning rate
                max_depth=6,        # Limited depth for small data
                l2_regularization=0.0,  # No regularization
                min_samples_leaf=1,
                max_bins=32,        # Reduced bins for small datasets
                random_state=42
            ))
        ]),
        "VotingR": Pipeline([
            ("model", VotingRegressor(estimators=[
                ('rf', RandomForestRegressor(n_estimators=300, max_depth=None, min_samples_leaf=1, random_state=42, n_jobs=-1)),
                ('gbr', GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, random_state=42)),
                ('etr', ExtraTreesRegressor(n_estimators=300, max_depth=None, min_samples_leaf=1, random_state=42, n_jobs=-1))
            ]))
        ]),
        "StackingR": Pipeline([
            ("model", StackingRegressor(
                estimators=[
                    ('rf', RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=1, random_state=42, n_jobs=1)),
                    ('gbr', GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=42)),
                    ('etr', ExtraTreesRegressor(n_estimators=200, max_depth=8, min_samples_leaf=1, random_state=42, n_jobs=1))
                ],
                final_estimator=RandomForestRegressor(  # Switch to RF as final estimator
                    n_estimators=100, max_depth=6, min_samples_leaf=1, random_state=42
                ),
                n_jobs=1,  # Use sequential processing to avoid issues with small datasets
                cv=2  # Use 2-fold CV to avoid requiring too many samples
            ))
        ]),
    }

    if model_type == 'all':
        return models
    if model_type == 'fast':
        return {k: models[k] for k in ["GBR", "RandomForestR", "HGBR"]}
    if model_type == 'trees':
        return {k: models[k] for k in ["ExtraTreesR", "RandomForestR", "GBR", "HGBR"]}
    # allow selecting a single model by key
    if model_type in models:
        return {model_type: models[model_type]}
    raise ValueError(f"Unknown model_type: {model_type}")

######################
# Training Functions #
######################

def _save_model(model, model_name, save_dir=MODELS_PATH):
    import joblib
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{model_name}.joblib")
    joblib.dump(model, save_path)
    logger.info(f"Model saved to {save_path}")

def train(model, X_train, Y_train, store_model=False):
    """
    Trains the given model on the training data. Optionally saves the trained model to disk.
    """
    logger.info("Training model...")
    model.fit(X_train, Y_train)

    if store_model:
        model_name = type(model.named_steps['model']).__name__
        _save_model(model, model_name)
        logger.info(f"Model {model_name} trained and saved.")

    return model

########################
# Evaluation functions #
########################

def _improved_metrics(X_test, Y_test):
    import sklearn.metrics as metrics

    accuracy = metrics.accuracy_score(Y_test, X_test)
    precision = metrics.precision_score(Y_test, X_test, average='weighted', zero_division=0)
    recall = metrics.recall_score(Y_test, X_test, average='weighted', zero_division=0)
    f1 = metrics.f1_score(Y_test, X_test, average='weighted', zero_division=0)

    return (accuracy, precision, recall, f1)

def evaluate(model, X_test, Y_test, more_metrics=False):
    """
    Evaluates the model on the test set and returns MAE and R2 scores. Optionally computes additional metrics.
    """

    logger.info("Evaluating model...")

    from sklearn.metrics import mean_absolute_error, r2_score
    Y_pred = model.predict(X_test)
    mae = mean_absolute_error(Y_test, Y_pred)
    r2 = r2_score(Y_test, Y_pred)

    logger.info(f"Evaluation results - MAE: {mae:.4f}, R2: {r2:.4f}")

    if more_metrics:
        metrics = _improved_metrics(Y_test, Y_pred)
        logger.info(f"Additional metrics - Accuracy: {metrics[0]:.4f}, Precision: {metrics[1]:.4f}, Recall: {metrics[2]:.4f}, F1 Score: {metrics[3]:.4f}")

    return mae, r2, metrics if more_metrics else None

######################
## Execute pipeline ##
######################

def predict_model(model_name, X_test):
    if isinstance(model_name, str):
        model_path = os.path.join(MODELS_PATH, f"{model_name}.joblib")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        import joblib
        model = joblib.load(model_path)
        logger.info(f"Loaded model from {model_path}")
    Y_pred = model.predict(X_test)
    return Y_pred

def train_and_predict_model(model_name, X_train, Y_train, X_test, Y_test, store_model=False, evaluate_results=False):
    model = _all_models(model_name)
    for name, model in model.items():
        logger.info(f"Selected model: {name}") 
        trained_model = train(model, X_train, Y_train, store_model)
        Y_pred = predict_model(trained_model, X_test)
        if evaluate_results:
            evaluate(trained_model, X_test, Y_test, more_metrics=True)
    return Y_pred

def train_model(model, X_train, Y_train, store_model=False):
    return train(model, X_train, Y_train, store_model)