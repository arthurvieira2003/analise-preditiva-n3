"""
Script de Deploy do Modelo
Serializa o melhor modelo usando Pickle e Joblib para uso em produção
"""

import pandas as pd
import numpy as np
import joblib
import pickle
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def load_best_model():
    """Carrega o melhor modelo baseado nos resultados de avaliação"""
    print("=== Identificando melhor modelo ===")
    
    # Carregar resultados de avaliação
    if os.path.exists('model_evaluation_results.csv'):
        df_results = pd.read_csv('model_evaluation_results.csv', index_col=0)
        
        # Melhor modelo baseado na média das métricas
        df_results['mean_score'] = df_results[['accuracy', 'precision', 'recall', 'f1_score']].mean(axis=1)
        best_model_name = df_results['mean_score'].idxmax()
        best_score = df_results.loc[best_model_name, 'mean_score']
        
        print(f"[OK] Melhor modelo identificado: {best_model_name}")
        print(f"  Score médio: {best_score:.4f}")
    else:
        # Se não houver resultados, usar XGBoost como padrão (geralmente melhor)
        print("[AVISO] Arquivo de resultados não encontrado. Usando XGBoost como padrão.")
        best_model_name = 'xgboost'
    
    # Carregar modelo
    model_path = f'models/{best_model_name}_joblib.joblib'
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Modelo não encontrado: {model_path}")
    
    model = joblib.load(model_path)
    print(f"[OK] Modelo carregado: {model_path}")
    
    return model, best_model_name

def load_preprocessors():
    """Carrega os preprocessadores salvos"""
    print("\n=== Carregando preprocessadores ===")
    
    preprocessors = {
        'scaler': joblib.load('models/scaler.joblib'),
        'label_encoders': joblib.load('models/label_encoders.joblib'),
        'numeric_columns': joblib.load('models/numeric_columns.joblib'),
        'categorical_columns': joblib.load('models/categorical_columns.joblib')
    }
    
    print("[OK] Preprocessadores carregados:")
    for key in preprocessors.keys():
        print(f"  - {key}")
    
    return preprocessors

def deploy_with_joblib(model, model_name, preprocessors):
    """Deploy do modelo usando Joblib"""
    print("\n" + "=" * 60)
    print("DEPLOY COM JOBLIB")
    print("=" * 60)
    
    os.makedirs('deployment', exist_ok=True)
    
    # Criar pacote de deploy
    deployment_package = {
        'model': model,
        'preprocessors': preprocessors,
        'model_name': model_name,
        'version': '1.0.0',
        'deployment_date': pd.Timestamp.now().isoformat()
    }
    
    # Salvar com Joblib
    joblib_path = 'deployment/model_package_joblib.joblib'
    joblib.dump(deployment_package, joblib_path)
    
    # Verificar tamanho do arquivo
    file_size = os.path.getsize(joblib_path) / (1024 * 1024)  # MB
    print(f"[OK] Pacote de deploy salvo: {joblib_path}")
    print(f"  Tamanho: {file_size:.2f} MB")
    
    return joblib_path

def deploy_with_pickle(model, model_name, preprocessors):
    """Deploy do modelo usando Pickle"""
    print("\n" + "=" * 60)
    print("DEPLOY COM PICKLE")
    print("=" * 60)
    
    os.makedirs('deployment', exist_ok=True)
    
    # Criar pacote de deploy
    deployment_package = {
        'model': model,
        'preprocessors': preprocessors,
        'model_name': model_name,
        'version': '1.0.0',
        'deployment_date': pd.Timestamp.now().isoformat()
    }
    
    # Salvar com Pickle
    pickle_path = 'deployment/model_package_pickle.pkl'
    with open(pickle_path, 'wb') as f:
        pickle.dump(deployment_package, f)
    
    # Verificar tamanho do arquivo
    file_size = os.path.getsize(pickle_path) / (1024 * 1024)  # MB
    print(f"[OK] Pacote de deploy salvo: {pickle_path}")
    print(f"  Tamanho: {file_size:.2f} MB")
    
    return pickle_path

def create_inference_script():
    """Cria script de exemplo para inferência"""
    print("\n=== Criando script de inferência ===")
    
    inference_script = '''"""
Script de Inferência - Exemplo de uso do modelo em produção
"""

import joblib
import pandas as pd
import numpy as np

def load_deployed_model(package_path='deployment/model_package_joblib.joblib'):
    """Carrega o modelo deployado"""
    package = joblib.load(package_path)
    return package['model'], package['preprocessors']

def preprocess_input(data, preprocessors):
    """Pré-processa dados de entrada"""
    # Converter para DataFrame se necessário
    if isinstance(data, dict):
        df = pd.DataFrame([data])
    else:
        df = data.copy()
    
    # Aplicar label encoders nas colunas categóricas
    label_encoders = preprocessors['label_encoders']
    categorical_columns = preprocessors['categorical_columns']
    
    for col in categorical_columns:
        if col in df.columns and col in label_encoders:
            le = label_encoders[col]
            # Tratar valores não vistos
            df[col] = df[col].astype(str)
            df[col] = df[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
            df[col] = le.transform(df[col])
    
    # Normalizar features numéricas
    scaler = preprocessors['scaler']
    numeric_columns = preprocessors['numeric_columns']
    
    for col in numeric_columns:
        if col not in df.columns:
            df[col] = 0  # Valor padrão para features faltantes
    
    df[numeric_columns] = scaler.transform(df[numeric_columns])
    
    return df

def predict(model, preprocessors, input_data):
    """Faz predição usando o modelo deployado"""
    # Pré-processar
    processed_data = preprocess_input(input_data, preprocessors)
    
    # Fazer predição
    prediction = model.predict(processed_data)
    probability = model.predict_proba(processed_data)[0] if hasattr(model, 'predict_proba') else None
    
    return {
        'prediction': int(prediction[0]),
        'prediction_label': 'Completou' if prediction[0] == 1 else 'Não Completou',
        'probability': probability.tolist() if probability is not None else None
    }

# Exemplo de uso
if __name__ == "__main__":
    # Carregar modelo
    model, preprocessors = load_deployed_model()
    
    # Dados de exemplo
    example_data = {
        'total_videos_watched': 10,
        'total_watch_time': 3600,
        'videos_completed': 5,
        'completion_rate': 0.5,
        'avg_watch_duration': 360,
        'account_age_days': 30,
        'video_duration': 600,
        'video_popularity': 100,
        'video_completion_rate': 0.6,
        'watch_duration': 300,
        'watch_percentage': 0.5,
        'last_position': 300,
        'hour_of_day': 14,
        'day_of_week': 2,
        'is_weekend': 0,
        'device_type': 'desktop',
        'category_name': 'Documentários'
    }
    
    # Fazer predição
    result = predict(model, preprocessors, example_data)
    
    print("Resultado da Predição:")
    print(f"  Predição: {result['prediction_label']}")
    if result['probability']:
        print(f"  Probabilidade (Não Completou): {result['probability'][0]:.2%}")
        print(f"  Probabilidade (Completou): {result['probability'][1]:.2%}")
'''
    
    with open('deployment/inference_example.py', 'w', encoding='utf-8') as f:
        f.write(inference_script)
    
    print("[OK] Script de inferência criado: deployment/inference_example.py")

def verify_deployment():
    """Verifica se o deploy foi bem-sucedido"""
    print("\n=== Verificando deploy ===")
    
    # Verificar arquivos
    files_to_check = [
        'deployment/model_package_joblib.joblib',
        'deployment/model_package_pickle.pkl',
        'deployment/inference_example.py'
    ]
    
    all_ok = True
    for filepath in files_to_check:
        if os.path.exists(filepath):
            size = os.path.getsize(filepath) / 1024  # KB
            print(f"[OK] {filepath} ({size:.2f} KB)")
        else:
            print(f"[ERRO] {filepath} não encontrado")
            all_ok = False
    
    if all_ok:
        print("\n[OK] Deploy verificado com sucesso!")
    else:
        print("\n[ERRO] Alguns arquivos de deploy estão faltando")
    
    return all_ok

def main():
    """Função principal"""
    print("=" * 60)
    print("DEPLOY DO MODELO")
    print("=" * 60)
    
    # Carregar melhor modelo
    model, model_name = load_best_model()
    
    # Carregar preprocessadores
    preprocessors = load_preprocessors()
    
    # Deploy com Joblib
    joblib_path = deploy_with_joblib(model, model_name, preprocessors)
    
    # Deploy com Pickle
    pickle_path = deploy_with_pickle(model, model_name, preprocessors)
    
    # Criar script de inferência
    create_inference_script()
    
    # Verificar deploy
    verify_deployment()
    
    print("\n" + "=" * 60)
    print("DEPLOY CONCLUÍDO COM SUCESSO!")
    print("=" * 60)
    print("\nArquivos de deploy criados:")
    print(f"  - {joblib_path}")
    print(f"  - {pickle_path}")
    print("  - deployment/inference_example.py")
    print("\nPara usar o modelo em produção, carregue o pacote e use o script de inferência.")

if __name__ == "__main__":
    main()

