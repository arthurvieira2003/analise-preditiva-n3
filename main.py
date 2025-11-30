"""
Script Principal - Executa todo o pipeline de análise preditiva
"""

import os
import sys

def run_pipeline():
    """Executa o pipeline completo"""
    print("=" * 60)
    print("PIPELINE DE ANÁLISE PREDITIVA")
    print("=" * 60)
    
    steps = [
        ("Extração de Dados", "extract_data.py"),
        ("Pré-processamento", "preprocess_data.py"),
        ("Treinamento de Modelos", "train_models.py"),
        ("Avaliação de Modelos", "evaluate_models.py"),
        ("Deploy do Modelo", "deploy_model.py")
    ]
    
    for step_name, script_name in steps:
        print(f"\n{'=' * 60}")
        print(f"EXECUTANDO: {step_name}")
        print(f"{'=' * 60}\n")
        
        if not os.path.exists(script_name):
            print(f"[ERRO] Script não encontrado: {script_name}")
            continue
        
        # Executar script
        exit_code = os.system(f"python {script_name}")
        
        if exit_code != 0:
            print(f"\n[ERRO] Erro ao executar {step_name}")
            print("Pipeline interrompido.")
            return False
        else:
            print(f"\n[OK] {step_name} concluído com sucesso!")
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETO EXECUTADO COM SUCESSO!")
    print("=" * 60)
    return True

if __name__ == "__main__":
    success = run_pipeline()
    sys.exit(0 if success else 1)

