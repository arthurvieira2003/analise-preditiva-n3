"""
Script para gerar dados sintéticos quando o MongoDB não está disponível
Gera dados no mesmo formato que seria extraído do MongoDB
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_sample_data(num_records=500):
    """Gera dados sintéticos para teste"""
    print("=== Gerando dados sintéticos ===")
    
    np.random.seed(42)
    random.seed(42)
    
    # Categorias
    categories = ['Documentários', 'Aventura', 'Comédia', 'Drama', 'Ficção Científica', 
                  'Terror', 'Romance', 'Ação', 'Animação', 'Suspense']
    
    # Dispositivos
    devices = ['desktop', 'mobile', 'tablet', 'smart_tv']
    
    # Gerar dados
    data = []
    
    # Gerar IDs únicos
    num_users = 50
    num_videos = 100
    
    user_ids = [f"user_{i}" for i in range(num_users)]
    video_ids = [f"video_{i}" for i in range(num_videos)]
    
    # Estatísticas dos usuários (simuladas)
    user_stats = {}
    for user_id in user_ids:
        user_stats[user_id] = {
            'total_videos_watched': np.random.randint(5, 30),
            'total_watch_time': np.random.randint(1800, 36000),
            'videos_completed': np.random.randint(2, 15),
            'avg_watch_duration': np.random.randint(180, 1800),
            'account_age_days': np.random.randint(1, 365)
        }
        user_stats[user_id]['completion_rate'] = (
            user_stats[user_id]['videos_completed'] / 
            user_stats[user_id]['total_videos_watched']
        )
    
    # Estatísticas dos vídeos (simuladas)
    video_stats = {}
    for video_id in video_ids:
        video_stats[video_id] = {
            'total_views': np.random.randint(1, 50),
            'video_completion_rate': np.random.uniform(0.2, 0.9),
            'video_duration': np.random.randint(300, 3600)  # 5 min a 1 hora
        }
        video_stats[video_id]['video_popularity'] = video_stats[video_id]['total_views']
    
    # Gerar registros de watch_history
    for i in range(num_records):
        user_id = random.choice(user_ids)
        video_id = random.choice(video_ids)
        
        video_duration = video_stats[video_id]['video_duration']
        
        # Determinar se completou baseado em probabilidade
        base_completion_prob = 0.4
        user_completion_rate = user_stats[user_id]['completion_rate']
        video_completion_rate = video_stats[video_id]['video_completion_rate']
        
        # Probabilidade combinada
        completion_prob = (base_completion_prob + user_completion_rate + video_completion_rate) / 3
        
        # Watch duration baseado na probabilidade de conclusão
        if np.random.random() < completion_prob:
            watch_duration = video_duration  # Completou
            completed = True
            last_position = video_duration
        else:
            # Não completou - assistiu parcialmente
            watch_duration = np.random.randint(int(video_duration * 0.1), int(video_duration * 0.9))
            completed = False
            last_position = watch_duration
        
        watch_percentage = watch_duration / video_duration
        
        # Data aleatória nos últimos 30 dias
        watched_at = datetime.now() - timedelta(days=np.random.randint(0, 30))
        
        record = {
            '_id': f"record_{i}",
            'user_id': user_id,
            'video_id': video_id,
            'watched_at': watched_at,
            'watch_duration': watch_duration,
            'completed': completed,
            'last_position': last_position,
            'device_type': random.choice(devices),
            'device_os': random.choice(['Windows', 'Linux', 'macOS', 'Android', 'iOS']),
            'device_browser': random.choice(['Chrome', 'Firefox', 'Safari', 'Edge']),
            'video_duration': video_duration,
            'video_title': f"Vídeo {video_id}",
            'category_name': random.choice(categories),
            'category_slug': random.choice(categories).lower().replace(' ', '-'),
            'user_email': f"{user_id}@example.com",
            'user_created_at': datetime.now() - timedelta(days=user_stats[user_id]['account_age_days']),
            # Estatísticas do usuário
            'total_videos_watched': user_stats[user_id]['total_videos_watched'],
            'total_watch_time': user_stats[user_id]['total_watch_time'],
            'videos_completed': user_stats[user_id]['videos_completed'],
            'completion_rate': user_stats[user_id]['completion_rate'],
            'avg_watch_duration': user_stats[user_id]['avg_watch_duration'],
            'account_age_days': user_stats[user_id]['account_age_days'],
            # Estatísticas do vídeo
            'video_popularity': video_stats[video_id]['video_popularity'],
            'video_completion_rate': video_stats[video_id]['video_completion_rate'],
            # Features temporais
            'hour_of_day': watched_at.hour,
            'day_of_week': watched_at.weekday(),
            'is_weekend': 1 if watched_at.weekday() >= 5 else 0,
            # Features de interação
            'watch_percentage': watch_percentage
        }
        
        data.append(record)
    
    df = pd.DataFrame(data)
    
    print(f"[OK] Gerados {len(df)} registros sintéticos")
    print(f"[OK] Taxa de conclusão: {df['completed'].mean():.2%}")
    
    return df

def main():
    """Função principal"""
    print("=" * 60)
    print("GERAÇÃO DE DADOS SINTÉTICOS")
    print("=" * 60)
    
    df = generate_sample_data(num_records=500)
    
    # Salvar dados
    df.to_csv('extracted_data.csv', index=False)
    print(f"\n[OK] Dados salvos em: extracted_data.csv")
    
    print("\n=== Estatísticas do Dataset ===")
    print(f"Total de registros: {len(df)}")
    print(f"Total de features: {len(df.columns)}")
    print(f"\nDistribuição da variável alvo (completed):")
    print(df['completed'].value_counts())
    print(f"\nTaxa de conclusão: {df['completed'].mean():.2%}")
    
    print("\n" + "=" * 60)
    print("GERAÇÃO DE DADOS CONCLUÍDA!")
    print("=" * 60)

if __name__ == "__main__":
    main()

