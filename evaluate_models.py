"""
Script de Avaliação de Modelos
Avalia modelos usando três métricas: Accuracy, Precision e Recall
"""

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import joblib
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns

def load_models():
    """Carrega os modelos treinados"""
    print("=== Carregando modelos treinados ===")
    
    models = {}
    model_files = {
        'random_forest': 'models/random_forest_joblib.joblib',
        'svm': 'models/svm_joblib.joblib',
        'xgboost': 'models/xgboost_joblib.joblib'
    }
    
    for model_name, filepath in model_files.items():
        if os.path.exists(filepath):
            models[model_name] = joblib.load(filepath)
            print(f"[OK] {model_name} carregado")
        else:
            print(f"[ERRO] {model_name} não encontrado em {filepath}")
    
    return models

def load_test_data():
    """Carrega dados de teste"""
    X_test = pd.read_csv('X_test.csv')
    y_test = pd.read_csv('y_test.csv').values.ravel()
    return X_test, y_test

def evaluate_model(model, X_test, y_test, model_name):
    """Avalia um modelo usando múltiplas métricas"""
    print(f"\n{'=' * 60}")
    print(f"AVALIANDO {model_name.upper()}")
    print(f"{'=' * 60}")
    
    # Fazer predições
    y_pred = model.predict(X_test)
    
    # Calcular métricas
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    # Matriz de confusão
    cm = confusion_matrix(y_test, y_pred)
    
    # Exibir resultados
    print(f"\nMÉTRICAS DE DESEMPENHO:")
    print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"  Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"  F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
    
    print(f"\nMATRIZ DE CONFUSÃO:")
    print(f"                Predito")
    print(f"              Não  Sim")
    print(f"Real  Não    {cm[0,0]:4d} {cm[0,1]:4d}")
    print(f"      Sim    {cm[1,0]:4d} {cm[1,1]:4d}")
    
    # Relatório de classificação
    print(f"\nRELATÓRIO DE CLASSIFICAÇÃO:")
    print(classification_report(y_test, y_pred, target_names=['Não Completou', 'Completou']))
    
    return {
        'model_name': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm
    }

def explain_metrics():
    """Explica as características das métricas utilizadas"""
    print("\n" + "=" * 60)
    print("CARACTERÍSTICAS DAS MÉTRICAS UTILIZADAS")
    print("=" * 60)
    
    metrics_info = {
        'Accuracy (Acurácia)': {
            'definicao': 'Proporção de predições corretas em relação ao total de predições',
            'formula': 'Accuracy = (TP + TN) / (TP + TN + FP + FN)',
            'interpretacao': 'Mede a capacidade geral do modelo de fazer predições corretas',
            'vantagens': 'Fácil de interpretar, boa para classes balanceadas',
            'limitacoes': 'Pode ser enganosa quando há desbalanceamento de classes',
            'uso': 'Útil quando custos de FP e FN são similares'
        },
        'Precision (Precisão)': {
            'definicao': 'Proporção de predições positivas que são realmente positivas',
            'formula': 'Precision = TP / (TP + FP)',
            'interpretacao': 'Mede a confiabilidade das predições positivas do modelo',
            'vantagens': 'Importante quando falsos positivos são custosos',
            'limitacoes': 'Não considera falsos negativos',
            'uso': 'Crítico em casos onde predizer positivo incorretamente tem alto custo'
        },
        'Recall (Revocação/Sensibilidade)': {
            'definicao': 'Proporção de casos positivos reais que foram identificados corretamente',
            'formula': 'Recall = TP / (TP + FN)',
            'interpretacao': 'Mede a capacidade do modelo de encontrar todos os casos positivos',
            'vantagens': 'Importante quando falsos negativos são custosos',
            'limitacoes': 'Não considera falsos positivos',
            'uso': 'Crítico em casos onde perder casos positivos tem alto custo'
        }
    }
    
    for metric_name, info in metrics_info.items():
        print(f"\n{metric_name.upper()}")
        print(f"   Definição: {info['definicao']}")
        print(f"   Fórmula: {info['formula']}")
        print(f"   Interpretação: {info['interpretacao']}")
        print(f"   Vantagens: {info['vantagens']}")
        print(f"   Limitações: {info['limitacoes']}")
        print(f"   Quando usar: {info['uso']}")

def compare_models(results):
    """Compara os resultados dos modelos"""
    print("\n" + "=" * 60)
    print("COMPARAÇÃO DOS MODELOS")
    print("=" * 60)
    
    # Criar DataFrame com resultados
    df_results = pd.DataFrame(results)
    df_results = df_results.set_index('model_name')
    
    # Exibir tabela comparativa
    print("\nTABELA COMPARATIVA:")
    print(df_results[['accuracy', 'precision', 'recall', 'f1_score']].to_string())
    
    # Identificar melhor modelo em cada métrica
    print("\nMELHOR MODELO POR MÉTRICA:")
    for metric in ['accuracy', 'precision', 'recall', 'f1_score']:
        best_model = df_results[metric].idxmax()
        best_score = df_results[metric].max()
        print(f"   {metric.capitalize()}: {best_model} ({best_score:.4f})")
    
    # Melhor modelo geral (média das métricas)
    df_results['mean_score'] = df_results[['accuracy', 'precision', 'recall', 'f1_score']].mean(axis=1)
    best_overall = df_results['mean_score'].idxmax()
    print(f"\nMELHOR MODELO GERAL: {best_overall}")
    print(f"   Score médio: {df_results.loc[best_overall, 'mean_score']:.4f}")
    
    # Salvar resultados
    df_results.to_csv('model_evaluation_results.csv')
    print(f"\n[OK] Resultados salvos em: model_evaluation_results.csv")
    
    return df_results

def plot_comparison(results):
    """Cria gráficos de comparação dos modelos"""
    print("\n=== Gerando gráficos de comparação ===")
    
    df_results = pd.DataFrame(results)
    
    # Configurar estilo
    try:
        plt.style.use('seaborn-v0_8')
    except:
        plt.style.use('seaborn')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Comparação de Desempenho dos Modelos', fontsize=16, fontweight='bold')
    
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    
    for idx, (metric, name) in enumerate(zip(metrics, metric_names)):
        ax = axes[idx // 2, idx % 2]
        bars = ax.bar(df_results['model_name'], df_results[metric], 
                     color=['#3498db', '#e74c3c', '#2ecc71'])
        ax.set_title(name, fontsize=12, fontweight='bold')
        ax.set_ylabel('Score', fontsize=10)
        ax.set_ylim(0, 1)
        ax.grid(axis='y', alpha=0.3)
        
        # Adicionar valores nas barras
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=9)
        
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
    print("[OK] Gráfico salvo em: model_comparison.png")
    plt.close()

def main():
    """Função principal"""
    print("=" * 60)
    print("AVALIAÇÃO DE MODELOS")
    print("=" * 60)
    
    # Explicar métricas
    explain_metrics()
    
    # Carregar modelos e dados
    models = load_models()
    X_test, y_test = load_test_data()
    
    if not models:
        print("\n[ERRO] Nenhum modelo encontrado. Execute train_models.py primeiro.")
        return
    
    # Avaliar cada modelo
    results = []
    for model_name, model in models.items():
        result = evaluate_model(model, X_test, y_test, model_name)
        results.append(result)
    
    # Comparar modelos
    df_results = compare_models(results)
    
    # Gerar gráficos
    plot_comparison(results)
    
    print("\n" + "=" * 60)
    print("AVALIAÇÃO CONCLUÍDA COM SUCESSO!")
    print("=" * 60)

if __name__ == "__main__":
    main()

