import os

# Type of models 
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, IsolationForest
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.ensemble import StackingClassifier, VotingClassifier

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

def _all_models(model_type='all'):

    models = {
        "AdaBoost": Pipeline([
            ("scaler", RobustScaler()),
            ("model", AdaBoostClassifier(n_estimators=100))
        ]),
        "Bagging": Pipeline([
            ("scaler", RobustScaler()),
            ("model", BaggingClassifier(n_estimators=100))
        ]),
        "Extra_Trees": Pipeline([
            ("scaler", RobustScaler()),
            ("model", ExtraTreesClassifier(n_estimators=200, max_depth=10, min_samples_leaf=10, max_features=0.5))
        ]),
        "Random_Forest": Pipeline([
            ("scaler", RobustScaler()),
            ("model", RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=10, max_features=0.5))
        ]),
        "Gradient_Boosting": Pipeline([
            ("scaler", RobustScaler()),
            ("model", GradientBoostingClassifier(n_estimators=200, max_depth=5, learning_rate=0.1))
        ]),
        "Hist_Gradient_Boosting": Pipeline([
            ("scaler", RobustScaler()),
            ("model", HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.1))
        ]),
        "Isolation_Forest": Pipeline([
            ("scaler", RobustScaler()),
            ("model", IsolationForest(n_estimators=200, max_samples='auto', contamination='auto', random_state=42))
        ]),
        "Voting": Pipeline([
            ("scaler", RobustScaler()),
            ("model", VotingClassifier(estimators=[
                ('rf', RandomForestClassifier(n_estimators=100)),
                ('gb', GradientBoostingClassifier(n_estimators=100)),
                ('et', ExtraTreesClassifier(n_estimators=100))
            ], voting='hard'))
        ]),
        "Stacking": Pipeline([
            ("scaler", RobustScaler()),
            ("model", StackingClassifier(estimators=[
                ('rf', RandomForestClassifier(n_estimators=100)),
                ('gb', GradientBoostingClassifier(n_estimators=100)),
                ('et', ExtraTreesClassifier(n_estimators=100))
            ], final_estimator=RandomForestClassifier(n_estimators=100)))
        ])

    }
    
    return (models if model_type == 'all' else models[model_type]) 

#def _classifier_expected_data(dataset, expected_performance):


def plot_predictions(y_true, y_pred, r2, mae, model_name='Model', save_dir='/plots'):
    import matplotlib.pyplot as plt
    import numpy as np

    os.makedirs(save_dir, exist_ok=True)

    sample_num = len(y_true)

    f, (ax1, ax2) = plt.subplots(1, 2, sharey=True)
    ax1.plot(np.arange(sample_num), y_true, label='True Values')
    ax1.plot(np.arange(sample_num), y_pred, label='Predicted Values')
    ax1.set_title('True vs Predicted Values over Training Rounds')
    ax2.plot(np.arange(sample_num), r2, 'o', markersize=2)
    ax2.plot(np.arange(sample_num), mae, 'x', markersize=2)
    ax2.set_title('R2 and MAE over Training Rounds')
    f.grid(True)
    f.savefig(os.path.join(save_dir, f'{model_name}_true_vs_predicted.png'))

class Classifier:
    def __init__(self, model='Gradient_Boosting'):
        self.model = _all_models(model)

    def train(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)
    
    def evaluate(self, X, y):
        from sklearn.metrics import mean_absolute_error, r2_score
        y_pred = self.predict(X)
        mae = mean_absolute_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        return mae, r2
    
    def training_evaluation(self, X, y, training_rounds=5):

        list_y_pred = []
        list_y_true = []
        list_r2 = []
        list_mae = []

        for name, model in _all_models('all').items():
            for i in range(training_rounds):
                model.fit(X, y)
                y_pred = model.predict(X)
                from sklearn.metrics import mean_absolute_error, r2_score
                mae = mean_absolute_error(y, y_pred)
                r2 = r2_score(y, y_pred)
                print(f"[{i+1}/{training_rounds}] Model: {name} | MAE: {mae:.4f} | R2: {r2:.4f}")
                list_y_pred.append(y_pred)
                list_y_true.append(y)
                list_r2.append(r2)
                list_mae.append(mae)

            plot_predictions(list_y_true, list_y_pred, list_r2, list_mae, model_name=name)
