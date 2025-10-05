from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from src.data.data_processing import main as data_processing
from sklearn.model_selection import KFold, cross_val_score, GridSearchCV
import joblib
import os 
from pathlib import Path

# Grids simplificados para evitar problemas de multiprocessing
svr_grid = {
    'C': [0.1, 1, 10],
    'gamma': ['scale', 'auto'],
    'kernel': ['rbf', 'linear']
}
random_forest_grid = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}
xgboost_grid = {
    'n_estimators': [100, 200],
    'max_depth': [3, 6, 10],
    'learning_rate': [0.05, 0.1],
    'subsample': [0.8, 1.0]
}


def train_xgboost(X_train, y_train, kfold, xgboost_grid):
    model = XGBRegressor()
    
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=xgboost_grid,
        cv=kfold,
        scoring='neg_mean_squared_error',
        verbose=1,
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    print("Melhores hiperparâmetros encontrados:")
    print(grid_search.best_params_)
    
    best_rmse = -grid_search.best_score_
    print(f"Melhor RMSE encontrado: {best_rmse:.4f}")
    
    return grid_search

    
def train_random_forest(X_train, y_train, kfold, random_forest_grid):
    model = RandomForestRegressor()
    
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=random_forest_grid,
        cv=kfold,
        scoring='neg_mean_squared_error',
        verbose=1,
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    print("Melhores hiperparâmetros encontrados:")
    print(grid_search.best_params_)
    
    best_rmse = -grid_search.best_score_
    print(f"Melhor RMSE encontrado: {best_rmse:.4f}")
    
    return grid_search

def train_svr(X_train, y_train, svr_grid, kfold):
    model = SVR()
    
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=svr_grid,
        cv=kfold,
        scoring='neg_mean_squared_error',
        verbose=1,
        n_jobs=1  # SVR funciona melhor com n_jobs=1
    )
    
    grid_search.fit(X_train, y_train)
    print("Melhores hiperparâmetros encontrados:")
    print(grid_search.best_params_)
    
    best_rmse = (-grid_search.best_score_) ** 0.5
    print(f"Melhor RMSE encontrado: {best_rmse:.4f}")
    
    return grid_search
    
    
def main():
    models_path = Path.cwd() / "models"
    if not models_path.exists():
        models_path.mkdir(parents=True)
    
    X_train, X_test, y_train, y_test = data_processing()
    
    # Usar menos folds para evitar problemas de multiprocessing
    kfold = KFold(n_splits=10, shuffle=True, random_state=42)
    

    print("Treinando SVR...")
    svr_grid_search = train_svr(X_train, y_train, svr_grid, kfold)
    print("✓ SVR concluído")
    
    print("Treinando Random Forest...")
    random_forest_grid_search = train_random_forest(X_train, y_train, kfold, random_forest_grid)
    print("✓ Random Forest concluído")
    
    print("Treinando XGBoost...")
    xgboost_grid_search = train_xgboost(X_train, y_train, kfold, xgboost_grid)
    print("✓ XGBoost concluído")
    
    print("Salvando modelos...")
    joblib.dump(svr_grid_search, models_path / "svr_grid_search.joblib")
    joblib.dump(random_forest_grid_search, models_path / "random_forest_grid_search.joblib")
    joblib.dump(xgboost_grid_search, models_path / "xgboost_grid_search.joblib")
    print("✓ Modelos salvos com sucesso!")
    
if __name__ == "__main__":
    main()
    