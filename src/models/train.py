import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from src.models.metrics import classification_metrics, save_metrics
from src.models.pipeline import create_pipeline

TARGET_COLUMN = "default.payment.next.month"


def load_split(train_path: str, test_path: str):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    if TARGET_COLUMN not in train_df.columns:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")

    drop_cols = [TARGET_COLUMN]
    if "ID" in train_df.columns:
        drop_cols.append("ID")

    X_train = train_df.drop(columns=drop_cols)
    y_train = train_df[TARGET_COLUMN]
    X_test = test_df.drop(columns=drop_cols)
    y_test = test_df[TARGET_COLUMN]
    return X_train, X_test, y_train, y_test


def get_model_and_params(model_name: str, random_state: int):
    if model_name == "logreg":
        model = LogisticRegression(
            max_iter=1000, solver="liblinear", random_state=random_state
        )
        params = {
            "classifier__C": [0.1, 1.0, 10.0],
            "classifier__penalty": ["l1", "l2"],
        }
        return model, params

    if model_name == "rf":
        model = RandomForestClassifier(random_state=random_state)
        params = {
            "classifier__n_estimators": [200, 400],
            "classifier__max_depth": [6, 10, None],
            "classifier__min_samples_leaf": [1, 2, 4],
        }
        return model, params

    model = GradientBoostingClassifier(random_state=random_state)
    params = {
        "classifier__n_estimators": [100, 200],
        "classifier__learning_rate": [0.05, 0.1],
        "classifier__max_depth": [2, 3],
    }
    return model, params


def plot_roc_curve(y_true, y_proba, output_path: str) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, label="ROC curve")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output)
    plt.close()


def train_and_evaluate(
    train_path: str,
    test_path: str,
    model_name: str,
    search_method: str,
    random_state: int,
    cv_folds: int,
    n_iter: int,
):
    X_train, X_test, y_train, y_test = load_split(train_path, test_path)
    model, params = get_model_and_params(model_name, random_state)
    pipeline = create_pipeline(model)

    if search_method == "random":
        search = RandomizedSearchCV(
            pipeline,
            params,
            n_iter=n_iter,
            scoring="roc_auc",
            cv=cv_folds,
            n_jobs=-1,
            random_state=random_state,
        )
    else:
        search = GridSearchCV(
            pipeline,
            params,
            scoring="roc_auc",
            cv=cv_folds,
            n_jobs=-1,
        )

    search.fit(X_train, y_train)
    best_estimator = search.best_estimator_

    y_pred = best_estimator.predict(X_test)
    y_proba = best_estimator.predict_proba(X_test)[:, 1]
    metrics = classification_metrics(y_test, y_pred, y_proba)

    return best_estimator, metrics, search.best_params_, (y_test, y_proba)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train credit default model.")
    parser.add_argument("--train-path", required=True)
    parser.add_argument("--test-path", required=True)
    parser.add_argument("--model-out", default="models/credit_default_model.pkl")
    parser.add_argument("--metrics-out", default="metrics.json")
    parser.add_argument("--roc-plot", default="reports/figures/roc_curve.png")
    parser.add_argument("--model", choices=["logreg", "rf", "gb"], default="gb")
    parser.add_argument(
        "--search-method", choices=["grid", "random"], default="grid"
    )
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--n-iter", type=int, default=10)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--tracking-uri",
        default="mlruns",
        help="MLflow tracking URI (default: local ./mlruns).",
    )
    parser.add_argument(
        "--experiment-name",
        default="credit_default_experiments",
        help="MLflow experiment name.",
    )
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)

    with mlflow.start_run(run_name=f"{args.model}_{args.search_method}"):
        estimator, metrics, best_params, roc_inputs = train_and_evaluate(
            train_path=args.train_path,
            test_path=args.test_path,
            model_name=args.model,
            search_method=args.search_method,
            random_state=args.random_state,
            cv_folds=args.cv_folds,
            n_iter=args.n_iter,
        )

        mlflow.log_param("model", args.model)
        mlflow.log_param("search_method", args.search_method)
        mlflow.log_params(best_params)
        for key, value in metrics.items():
            mlflow.log_metric(key, value)

        plot_roc_curve(roc_inputs[0], roc_inputs[1], args.roc_plot)
        mlflow.log_artifact(args.roc_plot)

        model_path = Path(args.model_out)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(estimator, model_path)
        mlflow.sklearn.log_model(estimator, "model")

        save_metrics(metrics, args.metrics_out)


if __name__ == "__main__":
    main()
