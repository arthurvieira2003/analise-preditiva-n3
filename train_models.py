"""
Script de Treinamento de Modelos
Treina três algoritmos diferentes: Random Forest, SVM e XGBoost
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
import joblib
import os
import time

def load_processed_data():
    """Carrega os dados pré-processados"""
    print("=== Carregando dados pré-processados ===")
    
    X_train = pd.read_csv('X_train.csv')
    X_test = pd.read_csv('X_test.csv')
    y_train = pd.read_csv('y_train.csv').values.ravel()
    y_test = pd.read_csv('y_test.csv').values.ravel()
    
    print(f"[OK] Dados carregados:")
    print(f"  - Treino: {len(X_train)} amostras")
    print(f"  - Teste: {len(X_test)} amostras")
    
    return X_train, X_test, y_train, y_test

def train_random_forest(X_train, y_train):
    """Treina modelo Random Forest"""
    print("\n" + "=" * 60)
    print("TREINANDO RANDOM FOREST")
    print("=" * 60)
    
    start_time = time.time()
    
    # Hiperparâmetros para busca
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5],
        'random_state': [42]
    }
    
    # Criar modelo base
    rf = RandomForestClassifier()
    
    # Busca de hiperparâmetros (limitado para velocidade)
    print("Buscando melhores hiperparâmetros...")
    grid_search = GridSearchCV(
        rf, param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=1
    )
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    training_time = time.time() - start_time
    
    print(f"\n[OK] Melhores hiperparâmetros: {grid_search.best_params_}")
    print(f"[OK] Tempo de treinamento: {training_time:.2f} segundos")
    
    return best_model, training_time

def train_svm(X_train, y_train):
    """Treina modelo SVM"""
    print("\n" + "=" * 60)
    print("TREINANDO SUPPORT VECTOR MACHINE (SVM)")
    print("=" * 60)
    
    start_time = time.time()
    
    # Para SVM, vamos usar uma amostra menor se o dataset for muito grande
    # para acelerar o treinamento
    if len(X_train) > 10000:
        print(f"Dataset grande ({len(X_train)} amostras). Usando amostra de 10000 para treinamento rápido.")
        sample_idx = np.random.choice(len(X_train), 10000, replace=False)
        X_train_sample = X_train.iloc[sample_idx]
        y_train_sample = y_train[sample_idx]
    else:
        X_train_sample = X_train
        y_train_sample = y_train
    
    # Hiperparâmetros para busca
    param_grid = {
        'C': [0.1, 1, 10],
        'kernel': ['rbf', 'linear'],
        'gamma': ['scale', 'auto'],
        'random_state': [42],
        'probability': [True]  # Necessário para algumas métricas
    }
    
    # Criar modelo base
    svm = SVC()
    
    # Busca de hiperparâmetros
    print("Buscando melhores hiperparâmetros...")
    grid_search = GridSearchCV(
        svm, param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=1
    )
    grid_search.fit(X_train_sample, y_train_sample)
    
    # Treinar no dataset completo com melhores hiperparâmetros
    best_params = grid_search.best_params_
    best_model = SVC(**best_params)
    best_model.fit(X_train_sample, y_train_sample)
    
    training_time = time.time() - start_time
    
    print(f"\n[OK] Melhores hiperparâmetros: {best_params}")
    print(f"[OK] Tempo de treinamento: {training_time:.2f} segundos")
    
    return best_model, training_time

def train_xgboost(X_train, y_train):
    """Treina modelo XGBoost"""
    print("\n" + "=" * 60)
    print("TREINANDO XGBOOST")
    print("=" * 60)
    
    start_time = time.time()
    
    # Hiperparâmetros para busca
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1],
        'random_state': [42]
    }
    
    # Criar modelo base
    xgb = XGBClassifier(eval_metric='logloss')
    
    # Busca de hiperparâmetros
    print("Buscando melhores hiperparâmetros...")
    grid_search = GridSearchCV(
        xgb, param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=1
    )
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    training_time = time.time() - start_time
    
    print(f"\n[OK] Melhores hiperparâmetros: {grid_search.best_params_}")
    print(f"[OK] Tempo de treinamento: {training_time:.2f} segundos")
    
    return best_model, training_time

def save_models(models_dict):
    """Salva os modelos treinados"""
    print("\n" + "=" * 60)
    print("SALVANDO MODELOS")
    print("=" * 60)
    
    os.makedirs('models', exist_ok=True)
    
    for model_name, model in models_dict.items():
        # Salvar com Joblib
        joblib_path = f'models/{model_name}_joblib.joblib'
        joblib.dump(model, joblib_path)
        print(f"[OK] {model_name} salvo com Joblib: {joblib_path}")
        
        # Salvar com Pickle
        import pickle
        pickle_path = f'models/{model_name}_pickle.pkl'
        with open(pickle_path, 'wb') as f:
            pickle.dump(model, f)
        print(f"[OK] {model_name} salvo com Pickle: {pickle_path}")

def main():
    """Função principal"""
    print("=" * 60)
    print("TREINAMENTO DE MODELOS")
    print("=" * 60)
    
    # Carregar dados
    X_train, X_test, y_train, y_test = load_processed_data()
    
    # Dicionário para armazenar modelos
    models = {}
    training_times = {}
    
    # Treinar Random Forest
    rf_model, rf_time = train_random_forest(X_train, y_train)
    models['random_forest'] = rf_model
    training_times['random_forest'] = rf_time
    
    # Treinar SVM
    svm_model, svm_time = train_svm(X_train, y_train)
    models['svm'] = svm_model
    training_times['svm'] = svm_time
    
    # Treinar XGBoost
    xgb_model, xgb_time = train_xgboost(X_train, y_train)
    models['xgboost'] = xgb_model
    training_times['xgboost'] = xgb_time
    
    # Salvar modelos
    save_models(models)
    
    # Resumo
    print("\n" + "=" * 60)
    print("RESUMO DO TREINAMENTO")
    print("=" * 60)
    for model_name, time_taken in training_times.items():
        print(f"{model_name.upper()}: {time_taken:.2f} segundos")
    
    print("\n" + "=" * 60)
    print("TREINAMENTO CONCLUÍDO COM SUCESSO!")
    print("=" * 60)
    
    return models, X_test, y_test

if __name__ == "__main__":
    main()

