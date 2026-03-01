import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor


def train_best_model(X_train, X_test, y_train, y_test):

    if y_train.dtype == "object" or y_train.nunique() <= 10:
        task = "classification"
    else:
        task = "regression"

    print("Detected Task:", task)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results = {}
    best_models = {}
    fit_status_all = {}

    if task == "classification":

        models = {

            "Logistic Regression": (
                LogisticRegression(max_iter=2000),
                {
                    "C": [0.01, 0.1, 1, 10],
                    "penalty": ["l2"],
                    "solver": ["lbfgs"]
                }
            ),

            "KNN": (
                KNeighborsClassifier(),
                {
                    "n_neighbors": [3, 5, 7, 9],
                    "weights": ["uniform", "distance"],
                    "metric": ["euclidean", "manhattan"]
                }
            ),

            "SVM": (
                SVC(),
                {
                    "C": [0.1, 1, 10],
                    "kernel": ["rbf", "linear"],
                    "gamma": ["scale", "auto"]
                }
            ),

            "Random Forest": (
                RandomForestClassifier(random_state=42),
                {
                    "n_estimators": [100, 200],
                    "max_depth": [None, 5, 10],
                    "min_samples_split": [2, 5],
                    "min_samples_leaf": [1, 2],
                    "max_features": ["sqrt", "log2"]
                }
            ),

            "Gradient Boosting": (
                GradientBoostingClassifier(),
                {
                    "n_estimators": [100, 200],
                    "learning_rate": [0.01, 0.1],
                    "max_depth": [3, 5],
                    "subsample": [0.8, 1.0]
                }
            )
        }

    else:

        models = {

            "Ridge": (
                Ridge(),
                {
                    "alpha": [0.1, 1, 10],
                    "solver": ["auto", "svd", "cholesky"]
                }
            ),

            "KNN": (
                KNeighborsRegressor(),
                {
                    "n_neighbors": [3, 5, 7],
                    "weights": ["uniform", "distance"],
                    "metric": ["euclidean", "manhattan"]
                }
            ),

            "SVR": (
                SVR(),
                {
                    "C": [0.1, 1, 10],
                    "kernel": ["rbf", "linear"],
                    "gamma": ["scale", "auto"]
                }
            ),

            "Random Forest": (
                RandomForestRegressor(random_state=42),
                {
                    "n_estimators": [100, 200],
                    "max_depth": [None, 5, 10],
                    "min_samples_split": [2, 5],
                    "min_samples_leaf": [1, 2],
                    "max_features": ["sqrt", "log2"]
                }
            ),

            "Gradient Boosting": (
                GradientBoostingRegressor(),
                {
                    "n_estimators": [100, 200],
                    "learning_rate": [0.01, 0.1],
                    "max_depth": [3, 5],
                    "subsample": [0.8, 1.0]
                }
            )
        }

    for name, (model, param_grid) in models.items():

        print(f"\nTuning {name}...")

        if name in ["Logistic Regression", "KNN", "SVM", "Ridge", "SVR"]:
            X_tr = X_train_scaled
            X_te = X_test_scaled
        else:
            X_tr = X_train
            X_te = X_test

        grid = GridSearchCV(model, param_grid, cv=5, n_jobs=-1)
        grid.fit(X_tr, y_train)

        best_model = grid.best_estimator_

      
        train_score = best_model.score(X_tr, y_train)
        cv_score = grid.best_score_
        test_score = best_model.score(X_te, y_test)

        if train_score - test_score > 0.1:
            fit_status = "Overfitting"
        elif train_score < 0.7 and test_score < 0.7:
            fit_status = "Underfitting"
        else:
            fit_status = "Good Fit"
        # -------------------------------

        results[name] = test_score
        best_models[name] = best_model
        fit_status_all[name] = fit_status

        print("Best Params:", grid.best_params_)
        print("Train Score:", round(train_score, 4))
        print("CV Score:", round(cv_score, 4))
        print("Test Score:", round(test_score, 4))
        print("Fit Status:", fit_status)

    best_model_name = max(results, key=results.get)
    best_score = results[best_model_name]
    best_model = best_models[best_model_name]

    print("\n==============================")
    print("BEST MODEL:", best_model_name)
    print("BEST SCORE:", best_score)
    print("FIT STATUS:", fit_status_all[best_model_name])
    print("==============================")

    return best_model, results, scaler, fit_status_all