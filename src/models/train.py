import mlflow
import mlflow.sklearn
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score


from config.config import (
    RANDOM_STATE, MLFLOW_TRACKING_URI, MLFLOW_EXP_PIPELINE,
    ARTIFACT_PIPELINE, ACCURACY_THRESHOLD
)
from src.utils.io import save_artifact 

def _setup_mlflow(experiment_name: str) -> None:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(experiment_name)

def train_pipeline(pipeline, X_train, y_train) -> str:
    def objective_lr(trial):
        params = {
            'classifier__C': trial.suggest_float('classifier__C', 0.001, 100, log=True),
            'classifier__penalty': trial.suggest_categorical('classifier__penalty', ['l1', 'l2']),
            'classifier__solver': trial.suggest_categorical('classifier__solver', ['liblinear', 'saga']),
            'classifier__max_iter': trial.suggest_int('classifier__max_iter', 500, 2000),
        }
        
        if params['classifier__solver'] == 'liblinear' and params['classifier__penalty'] not in ['l1', 'l2']:
            params['classifier__penalty'] = 'l2'
        
        pipeline.set_params(**params)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='accuracy', n_jobs=-1)
        return scores.mean()

        

    print("Optimizing Logistic Regression...")
    from optuna.samplers import TPESampler
    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study_lr = optuna.create_study(direction='maximize', study_name='logistic_regression_optimization', sampler=sampler)
    study_lr.optimize(objective_lr, n_trials=30, show_progress_bar=True)
    
    _setup_mlflow(MLFLOW_EXP_PIPELINE)

    with mlflow.start_run() as run:
        #log parameter
        #model_params = pipeline.named_steps['classifier'].get_params()
        #mlflow.log_params(model_params)
        pipeline.set_params(**study_lr.best_params)

        #training
        pipeline.fit(X_train, y_train)
        
        mlflow.log_params(study_lr.best_params)
        mlflow.log_metric("cv_accuracy", study_lr.best_value)

        mlflow.sklearn.log_model(pipeline, artifact_path="model")
        
        save_artifact(pipeline, ARTIFACT_PIPELINE)
        
        print(f"Pipeline trained. Run ID: {run.info.run_id}")
        return run.info.run_id