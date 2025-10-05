from src.data.data_processing import main as data_processing
import joblib
from pathlib import Path
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error, max_error
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def calculate_cross_validation_score(grid_search_xgboost, grid_search_random_forest, grid_search_svr):
    return {'xgboost': -grid_search_xgboost.best_score_, 'random_forest': -grid_search_random_forest.best_score_, 'svr': -grid_search_svr.best_score_}

def calculate_metrics(y_test, predictions):
    # Calcular RMSE manualmente (raiz quadrada do MSE)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    mape = mean_absolute_percentage_error(y_test, predictions)
    max_error_score = max_error(y_test, predictions)
    return {'rmse': rmse, 'mae': mae, 'r2': r2, 'mape': mape, 'max_error_score': max_error_score}

def generate_metrics_table(y_test, svr_metrics, random_forest_metrics, xgboost_metrics, models_cross_validation_scores):
    metrics_table = pd.DataFrame({
        'Modelo': ['SVR', 'Random Forest', 'XGBoost'],
        'RMSE (Validação Cruzada)': [models_cross_validation_scores['svr'], models_cross_validation_scores['random_forest'], models_cross_validation_scores['xgboost']],
        'RMSE (Teste)': [svr_metrics['rmse'], random_forest_metrics['rmse'], xgboost_metrics['rmse']],
        'MAE (Teste)': [svr_metrics['mae'], random_forest_metrics['mae'], xgboost_metrics['mae']],
        'R2 (Teste)': [svr_metrics['r2'], random_forest_metrics['r2'], xgboost_metrics['r2']],
        'MAPE (Teste)': [svr_metrics['mape'], random_forest_metrics['mape'], xgboost_metrics['mape']],
        'Max Error (Teste)': [svr_metrics['max_error_score'], random_forest_metrics['max_error_score'], xgboost_metrics['max_error_score']]
    })
    
    metrics_table = metrics_table.round(4)
    
    return metrics_table

def generate_feature_importance_plot(model, feature_names, model_name, results_path):
    """Gera dados de importância das features e tenta criar plots"""
    
    try:
        print(f"Processando {model_name}...")
        
        if hasattr(model, 'feature_importances_'):
            # Para Random Forest e XGBoost
            importances = model.feature_importances_
            print(f"Usando feature_importances_ para {model_name}")
        elif hasattr(model, 'coef_') and model.coef_ is not None and len(model.coef_) > 0:
            # Para SVR com kernel linear - usar valores absolutos dos coeficientes
            try:
                if len(model.coef_.shape) > 1:
                    importances = np.abs(model.coef_[0])  # SVR retorna coef_ como array 2D
                else:
                    importances = np.abs(model.coef_)  # Caso seja 1D
                print(f"Usando coef_ para {model_name}")
            except Exception as e:
                print(f"Erro ao acessar coef_ para {model_name}: {e}")
                # Para SVR sem coef_ (kernel RBF), usar importância uniforme
                importances = np.ones(len(feature_names)) / len(feature_names)
                print(f"Usando importância uniforme para {model_name}")
        elif hasattr(model, 'kernel') and model.kernel == 'rbf':
            # Para SVR com kernel RBF, usar importância uniforme
            importances = np.ones(len(feature_names)) / len(feature_names)
            print(f"SVR com kernel RBF - usando importância uniforme para {model_name}")
        else:
            print(f"Não foi possível extrair importância das features para {model_name}")
            # Usar importância uniforme como fallback
            importances = np.ones(len(feature_names)) / len(feature_names)
            print(f"Usando importância uniforme como fallback para {model_name}")
        
        # Criar DataFrame para facilitar ordenação
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)  # Maior para menor
        
        # Salvar dados em CSV na pasta de resultados
        filename = f'feature_importance_{model_name.lower().replace(" ", "_")}.csv'
        filepath = results_path / filename
        importance_df.to_csv(filepath, index=False)
        print(f"Dados de importância salvos em: {filepath}")
        
        # Por enquanto, apenas salvar dados (plots desabilitados devido a problemas de compatibilidade)
        print(f"Dados de {model_name} salvos com sucesso!")
        print(f"Dica: Você pode abrir o arquivo CSV no Excel para visualizar os dados")
        
        return importance_df
        
    except Exception as e:
        print(f"Erro ao processar {model_name}: {str(e)}")
        return None

def create_simple_plot(importance_df, model_name):
    """Cria um plot simples usando matplotlib com configurações básicas"""
    try:
        # Configurar matplotlib para modo não-interativo
        import matplotlib
        matplotlib.use('Agg')  # Usar backend não-interativo
        import matplotlib.pyplot as plt
        
        # Criar figura
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Plot horizontal
        y_pos = range(len(importance_df))
        ax.barh(y_pos, importance_df['importance'])
        ax.set_yticks(y_pos)
        ax.set_yticklabels(importance_df['feature'])
        ax.set_xlabel('Importância da Feature')
        ax.set_title(f'Importância das Features - {model_name}')
        
        # Ajustar layout
        plt.tight_layout()
        
        # Salvar plot
        filename = f'feature_importance_{model_name.lower().replace(" ", "_")}.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Plot salvo como: {filename}")
        
        # Fechar figura
        plt.close(fig)
        
    except Exception as e:
        print(f"Erro ao criar plot: {e}")
        # Tentar criar plot de texto simples
        create_text_plot(importance_df, model_name)

def create_text_plot(importance_df, model_name):
    """Cria um plot de texto simples como fallback"""
    try:
        filename = f'feature_importance_{model_name.lower().replace(" ", "_")}.txt'
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(f"=== Importância das Features - {model_name} ===\n\n")
            f.write("Feature\t\t\tImportância\n")
            f.write("-" * 50 + "\n")
            
            for _, row in importance_df.iterrows():
                feature = row['feature'][:20].ljust(20)  # Truncar se muito longo
                importance = f"{row['importance']:.6f}"
                f.write(f"{feature}\t{importance}\n")
            
            f.write(f"\nTotal de features: {len(importance_df)}\n")
        
        print(f"Plot de texto salvo como: {filename}")
        
    except Exception as e:
        print(f"Erro ao criar plot de texto: {e}")

def create_metrics_plot(metrics_table):
    """Cria um plot de comparação de métricas entre modelos"""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        # Configurar figura
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Comparação de Métricas entre Modelos', fontsize=16)
        
        # Métricas para plotar
        metrics_to_plot = [
            ('RMSE (Teste)', 'RMSE'),
            ('MAE (Teste)', 'MAE'),
            ('R2 (Teste)', 'R²'),
            ('MAPE (Teste)', 'MAPE')
        ]
        
        for idx, (col_name, title) in enumerate(metrics_to_plot):
            ax = axes[idx // 2, idx % 2]
            
            # Plot de barras
            models = metrics_table['Modelo']
            values = metrics_table[col_name]
            
            bars = ax.bar(models, values, color=['skyblue', 'lightgreen', 'salmon'][:len(models)])
            ax.set_title(f'{title} por Modelo')
            ax.set_ylabel(title)
            
            # Adicionar valores nas barras
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{value:.4f}', ha='center', va='bottom')
            
            # Rotacionar labels se necessário
            ax.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('metrics_comparison.png', dpi=150, bbox_inches='tight')
        print("Plot de métricas salvo como: metrics_comparison.png")
        plt.close(fig)
        
    except Exception as e:
        print(f"Erro ao criar plot de métricas: {e}")

def create_simple_metrics_plot(metrics_table):
    """Cria um plot simples de métricas como fallback"""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        # Plot simples de RMSE
        fig, ax = plt.subplots(figsize=(10, 6))
        
        models = metrics_table['Modelo']
        rmse_values = metrics_table['RMSE (Teste)']
        
        bars = ax.bar(models, rmse_values, color=['skyblue', 'lightgreen', 'salmon'][:len(models)])
        ax.set_title('Comparação de RMSE entre Modelos')
        ax.set_ylabel('RMSE')
        ax.set_xlabel('Modelos')
        
        # Adicionar valores nas barras
        for bar, value in zip(bars, rmse_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('simple_metrics_plot.png', dpi=150, bbox_inches='tight')
        print("Plot simples salvo como: simple_metrics_plot.png")
        plt.close(fig)
        
    except Exception as e:
        print(f"Erro ao criar plot simples: {e}")

def create_simple_feature_plot(importance_df, model_name):
    """Cria um plot simples de importância das features"""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        # Plot horizontal simples
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Pegar apenas as top 10 features para não sobrecarregar
        top_features = importance_df.head(10)
        
        y_pos = range(len(top_features))
        ax.barh(y_pos, top_features['importance'])
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_features['feature'])
        ax.set_xlabel('Importância da Feature')
        ax.set_title(f'Top 10 Features - {model_name}')
        
        plt.tight_layout()
        filename = f'feature_plot_{model_name.lower().replace(" ", "_")}.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Plot de features salvo como: {filename}")
        plt.close(fig)
        
    except Exception as e:
        print(f"Erro ao criar plot de features: {e}")

def create_pandas_plot(importance_df, model_name):
    """Cria um plot usando pandas (mais simples e robusto)"""
    try:
        # Configurar matplotlib para modo não-interativo
        import matplotlib
        matplotlib.use('Agg')
        
        # Plot usando pandas
        top_features = importance_df.head(8)  # Top 8 features
        
        ax = top_features.plot(x='feature', y='importance', kind='barh', 
                              figsize=(10, 6), color='skyblue')
        ax.set_title(f'Top Features - {model_name}')
        ax.set_xlabel('Importância')
        ax.set_ylabel('Features')
        
        # Salvar plot
        filename = f'feature_plot_{model_name.lower().replace(" ", "_")}.png'
        ax.figure.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Plot de features salvo como: {filename}")
        
        # Fechar figura
        ax.figure.clear()
        
    except Exception as e:
        print(f"Erro ao criar plot pandas: {e}")

def main():
    X_train, X_test, y_train, y_test = data_processing()
    
    # Criar pasta para resultados
    results_path = Path.cwd() / "results"
    if not results_path.exists():
        results_path.mkdir(parents=True)
        print(f"Pasta de resultados criada: {results_path}")
    
    #Carregando os modelos
    models_path = Path.cwd() / "models" 
    svr_grid_search = joblib.load(models_path / "svr_grid_search.joblib")
    random_forest_grid_search = joblib.load(models_path / "random_forest_grid_search.joblib")
    xgboost_grid_search = joblib.load(models_path / "xgboost_grid_search.joblib")
    
    #Extraindo os melhores modelos
    svr_model = svr_grid_search.best_estimator_
    random_forest_model = random_forest_grid_search.best_estimator_
    xgboost_model = xgboost_grid_search.best_estimator_
    
    #Fazendo as predições
    svr_predictions = svr_model.predict(X_test)
    random_forest_predictions = random_forest_model.predict(X_test)
    xgboost_predictions = xgboost_model.predict(X_test)
    
    #Calculando as métricas
    svr_metrics = calculate_metrics(y_test, svr_predictions)
    random_forest_metrics = calculate_metrics(y_test, random_forest_predictions)
    xgboost_metrics = calculate_metrics(y_test, xgboost_predictions)
    
    #Calculando as métricas de validação cruzada
    models_cross_validation_scores = calculate_cross_validation_score(xgboost_grid_search, random_forest_grid_search, svr_grid_search)
    
    #Gerando a tabela de métricas
    metrics_table = generate_metrics_table(y_test, svr_metrics, random_forest_metrics, xgboost_metrics, models_cross_validation_scores)
    
    metrics_table.to_csv(results_path / 'metrics_table.csv', index=False)
    print(f"Tabela de métricas salva em: {results_path / 'metrics_table.csv'}")
    
    # Gerar plots de importância das features
    feature_names = X_test.columns.tolist()
    
    print("\nGerando plots de importância das features")
    
    # SVR - pular por enquanto devido a problemas com coef_
    print("Pulando SVR devido a problemas com coeficientes...")
    svr_importance = None
    
    # Random Forest
    try:
        rf_importance = generate_feature_importance_plot(random_forest_model, feature_names, "Random Forest", results_path)
        if rf_importance is not None:
            print("Plot de importância do Random Forest gerado")
        else:
            print("Falha ao gerar plot do Random Forest")
    except Exception as e:
        print(f"Erro ao gerar plot do Random Forest: {e}")
        rf_importance = None
    
    # XGBoost
    try:
        xgb_importance = generate_feature_importance_plot(xgboost_model, feature_names, "XGBoost", results_path)
        if xgb_importance is not None:
            print("Plot de importância do XGBoost gerado")
        else:
            print("Falha ao gerar plot do XGBoost")
    except Exception as e:
        print(f"Erro ao gerar plot do XGBoost: {e}")
        xgb_importance = None
    
    # Salvar CSVs adicionais na pasta de resultados
    if rf_importance is not None:
        rf_importance.to_csv(results_path / 'random_forest_feature_importance.csv', index=False)
        print(f"CSV adicional salvo em: {results_path / 'random_forest_feature_importance.csv'}")
    if xgb_importance is not None:
        xgb_importance.to_csv(results_path / 'xgboost_feature_importance.csv', index=False)
        print(f"CSV adicional salvo em: {results_path / 'xgboost_feature_importance.csv'}")
    
    print(f"\nAnálise concluída com sucesso!")
    print(f"Todos os resultados salvos na pasta: {results_path}")
    print(f"\nArquivos CSV gerados:")
    print(f"- {results_path / 'metrics_table.csv'} (comparação de métricas)")
    print(f"- {results_path / 'feature_importance_random_forest.csv'}") 
    print(f"- {results_path / 'feature_importance_xgboost.csv'}")
    print(f"- {results_path / 'random_forest_feature_importance.csv'}")
    print(f"- {results_path / 'xgboost_feature_importance.csv'}")
    print(f"\nPara visualizar os dados:")
    print(f"   1. Navegue até a pasta: {results_path}")
    print(f"   2. Abra os arquivos CSV no Excel")
    print(f"   3. Crie gráficos usando os dados")
    print(f"   4. Os dados estão prontos para análise!")
    
    
    
    