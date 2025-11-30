"""
Script de Extração de Dados do MongoDB
Extrai dados das coleções e prepara para modelagem
"""

import pymongo
import pandas as pd
from datetime import datetime
import os

# Configuração do MongoDB
MONGO_URI = os.getenv('MONGO_URI', 'mongodb://admin:guerreirosdacatolica@189.126.105.186:27017')
DATABASE_NAME = os.getenv('DATABASE_NAME', 'video_streaming_platform')

def connect_mongodb():
    """Conecta ao MongoDB"""
    try:
        client = pymongo.MongoClient(MONGO_URI)
        db = client[DATABASE_NAME]
        print(f"[OK] Conectado ao MongoDB: {DATABASE_NAME}")
        return db
    except Exception as e:
        print(f"[ERRO] Erro ao conectar ao MongoDB: {e}")
        raise

def extract_data(db):
    """Extrai e agrega dados das coleções do MongoDB"""
    print("\n=== Extraindo dados do MongoDB ===")
    
    # Pipeline de agregação para juntar dados
    pipeline = [
        {
            '$lookup': {
                'from': 'videos',
                'localField': 'video_id',
                'foreignField': '_id',
                'as': 'video_info'
            }
        },
        {
            '$unwind': '$video_info'
        },
        {
            '$lookup': {
                'from': 'users',
                'localField': 'user_id',
                'foreignField': '_id',
                'as': 'user_info'
            }
        },
        {
            '$unwind': '$user_info'
        },
        {
            '$lookup': {
                'from': 'categories',
                'localField': 'video_info.category_id',
                'foreignField': '_id',
                'as': 'category_info'
            }
        },
        {
            '$unwind': '$category_info'
        },
        {
            '$project': {
                '_id': 1,
                'user_id': 1,
                'video_id': 1,
                'watched_at': 1,
                'watch_duration': 1,
                'completed': 1,
                'last_position': 1,
                'device_type': '$device_info.type',
                'device_os': '$device_info.os',
                'device_browser': '$device_info.browser',
                'video_duration': '$video_info.duration',
                'video_title': '$video_info.title',
                'category_name': '$category_info.name',
                'category_slug': '$category_info.slug',
                'user_email': '$user_info.email',
                'user_created_at': '$user_info.created_at'
            }
        }
    ]
    
    # Executar agregação
    watch_history = list(db.watch_history.aggregate(pipeline))
    print(f"[OK] Extraídos {len(watch_history)} registros de histórico")
    
    # Converter para DataFrame
    df = pd.DataFrame(watch_history)
    
    # Calcular estatísticas do usuário
    print("\n=== Calculando estatísticas dos usuários ===")
    user_stats = db.watch_history.aggregate([
        {
            '$group': {
                '_id': '$user_id',
                'total_videos_watched': {'$sum': 1},
                'total_watch_time': {'$sum': '$watch_duration'},
                'videos_completed': {'$sum': {'$cond': ['$completed', 1, 0]}},
                'avg_watch_duration': {'$avg': '$watch_duration'}
            }
        }
    ])
    
    user_stats_df = pd.DataFrame(list(user_stats))
    user_stats_df.rename(columns={'_id': 'user_id'}, inplace=True)
    user_stats_df['completion_rate'] = user_stats_df['videos_completed'] / user_stats_df['total_videos_watched']
    
    # Calcular estatísticas dos vídeos
    print("=== Calculando estatísticas dos vídeos ===")
    video_stats = db.watch_history.aggregate([
        {
            '$group': {
                '_id': '$video_id',
                'total_views': {'$sum': 1},
                'total_watch_time': {'$sum': '$watch_duration'},
                'completions': {'$sum': {'$cond': ['$completed', 1, 0]}}
            }
        }
    ])
    
    video_stats_df = pd.DataFrame(list(video_stats))
    video_stats_df.rename(columns={'_id': 'video_id'}, inplace=True)
    video_stats_df['video_popularity'] = video_stats_df['total_views']
    video_stats_df['video_completion_rate'] = video_stats_df['completions'] / video_stats_df['total_views']
    
    # Juntar estatísticas ao DataFrame principal
    df = df.merge(user_stats_df, on='user_id', how='left')
    df = df.merge(video_stats_df, on='video_id', how='left')
    
    # Feature engineering básico
    print("=== Criando features adicionais ===")
    
    # Converter datas
    df['watched_at'] = pd.to_datetime(df['watched_at'])
    df['user_created_at'] = pd.to_datetime(df['user_created_at'])
    
    # Features temporais
    df['hour_of_day'] = df['watched_at'].dt.hour
    df['day_of_week'] = df['watched_at'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    # Features de interação
    df['watch_percentage'] = df['watch_duration'] / df['video_duration']
    df['watch_percentage'] = df['watch_percentage'].clip(0, 1)  # Limitar entre 0 e 1
    
    # Idade da conta do usuário (em dias)
    df['account_age_days'] = (df['watched_at'] - df['user_created_at']).dt.days
    df['account_age_days'] = df['account_age_days'].fillna(0)
    
    # Preencher valores nulos
    df['completion_rate'] = df['completion_rate'].fillna(0)
    df['video_completion_rate'] = df['video_completion_rate'].fillna(0)
    df['total_videos_watched'] = df['total_videos_watched'].fillna(0)
    df['video_popularity'] = df['video_popularity'].fillna(0)
    
    print(f"[OK] Dataset final com {len(df)} registros e {len(df.columns)} colunas")
    
    return df

def save_data(df, filename='extracted_data.csv'):
    """Salva os dados extraídos em CSV"""
    df.to_csv(filename, index=False)
    print(f"\n[OK] Dados salvos em: {filename}")
    return filename

def main():
    """Função principal"""
    print("=" * 60)
    print("EXTRAÇÃO DE DADOS DO MONGODB")
    print("=" * 60)
    
    try:
        # Conectar ao MongoDB
        db = connect_mongodb()
        
        # Extrair dados
        df = extract_data(db)
        
        # Salvar dados
        save_data(df)
        
    except Exception as e:
        print(f"\n[AVISO] Erro ao conectar ao MongoDB: {e}")
        print("Gerando dados sintéticos para teste...")
        
        # Importar e usar gerador de dados sintéticos
        try:
            from generate_sample_data import generate_sample_data
            df = generate_sample_data(num_records=500)
            save_data(df)
        except ImportError:
            print("[ERRO] Não foi possível gerar dados sintéticos. Execute generate_sample_data.py primeiro.")
            return
    
    # Estatísticas básicas
    print("\n=== Estatísticas do Dataset ===")
    print(f"Total de registros: {len(df)}")
    print(f"Total de features: {len(df.columns)}")
    print(f"\nDistribuição da variável alvo (completed):")
    print(df['completed'].value_counts())
    print(f"\nTaxa de conclusão: {df['completed'].mean():.2%}")
    
    print("\n" + "=" * 60)
    print("EXTRAÇÃO CONCLUÍDA COM SUCESSO!")
    print("=" * 60)

if __name__ == "__main__":
    main()

