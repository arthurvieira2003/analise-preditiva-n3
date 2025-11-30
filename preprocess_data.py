"""
Script de Pré-processamento de Dados
Prepara os dados para modelagem de machine learning
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os

def load_data(filename='extracted_data.csv'):
    """Carrega os dados extraídos"""
    if not os.path.exists(filename):
        raise FileNotFoundError(f"Arquivo {filename} não encontrado. Execute extract_data.py primeiro.")
    
    df = pd.read_csv(filename)
    print(f"[OK] Dados carregados: {len(df)} registros")
    return df

def preprocess_data(df):
    """Pré-processa os dados para modelagem"""
    print("\n=== Pré-processamento de Dados ===")
    
    # Criar cópia para não modificar o original
    df_processed = df.copy()
    
    # Selecionar features para o modelo
    feature_columns = [
        # Features do usuário
        'total_videos_watched',
        'total_watch_time',
        'videos_completed',
        'completion_rate',
        'avg_watch_duration',
        'account_age_days',
        
        # Features do vídeo
        'video_duration',
        'video_popularity',
        'video_completion_rate',
        
        # Features da interação
        'watch_duration',
        'watch_percentage',
        'last_position',
        
        # Features temporais
        'hour_of_day',
        'day_of_week',
        'is_weekend',
        
        # Features categóricas (serão codificadas)
        'device_type',
        'category_name'
    ]
    
    # Verificar quais colunas existem
    available_features = [col for col in feature_columns if col in df_processed.columns]
    missing_features = [col for col in feature_columns if col not in df_processed.columns]
    
    if missing_features:
        print(f"[AVISO] Aviso: Features não encontradas: {missing_features}")
    
    # Selecionar apenas features disponíveis
    df_features = df_processed[available_features + ['completed']].copy()
    
    # Remover linhas com valores nulos críticos
    initial_count = len(df_features)
    df_features = df_features.dropna(subset=['completed', 'watch_duration', 'video_duration'])
    removed = initial_count - len(df_features)
    if removed > 0:
        print(f"[OK] Removidas {removed} linhas com valores nulos críticos")
    
    # Separar variável alvo
    y = df_features['completed'].astype(int)
    X = df_features.drop('completed', axis=1)
    
    # Codificar variáveis categóricas
    print("\n=== Codificando variáveis categóricas ===")
    categorical_columns = ['device_type', 'category_name']
    label_encoders = {}
    
    for col in categorical_columns:
        if col in X.columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le
            print(f"[OK] Codificada: {col} ({len(le.classes_)} categorias)")
    
    # Normalizar features numéricas
    print("\n=== Normalizando features numéricas ===")
    numeric_columns = X.select_dtypes(include=[np.number]).columns.tolist()
    scaler = StandardScaler()
    X[numeric_columns] = scaler.fit_transform(X[numeric_columns])
    print(f"[OK] Normalizadas {len(numeric_columns)} features numéricas")
    
    # Dividir em treino e teste
    print("\n=== Dividindo em conjuntos de treino e teste ===")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"[OK] Conjunto de treino: {len(X_train)} amostras")
    print(f"[OK] Conjunto de teste: {len(X_test)} amostras")
    print(f"[OK] Distribuição no treino - Completou: {y_train.sum()}, Não completou: {len(y_train) - y_train.sum()}")
    print(f"[OK] Distribuição no teste - Completou: {y_test.sum()}, Não completou: {len(y_test) - y_test.sum()}")
    
    # Salvar preprocessadores
    print("\n=== Salvando preprocessadores ===")
    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler, 'models/scaler.joblib')
    joblib.dump(label_encoders, 'models/label_encoders.joblib')
    joblib.dump(numeric_columns, 'models/numeric_columns.joblib')
    joblib.dump(categorical_columns, 'models/categorical_columns.joblib')
    print("[OK] Preprocessadores salvos em models/")
    
    return X_train, X_test, y_train, y_test, scaler, label_encoders

def save_processed_data(X_train, X_test, y_train, y_test):
    """Salva os dados processados"""
    print("\n=== Salvando dados processados ===")
    
    # Salvar como CSV para inspeção
    X_train.to_csv('X_train.csv', index=False)
    X_test.to_csv('X_test.csv', index=False)
    y_train.to_csv('y_train.csv', index=False)
    y_test.to_csv('y_test.csv', index=False)
    
    print("[OK] Dados processados salvos:")
    print("  - X_train.csv")
    print("  - X_test.csv")
    print("  - y_train.csv")
    print("  - y_test.csv")

def main():
    """Função principal"""
    print("=" * 60)
    print("PRÉ-PROCESSAMENTO DE DADOS")
    print("=" * 60)
    
    # Carregar dados
    df = load_data()
    
    # Pré-processar
    X_train, X_test, y_train, y_test, scaler, label_encoders = preprocess_data(df)
    
    # Salvar dados processados
    save_processed_data(X_train, X_test, y_train, y_test)
    
    print("\n" + "=" * 60)
    print("PRÉ-PROCESSAMENTO CONCLUÍDO COM SUCESSO!")
    print("=" * 60)
    
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    main()

