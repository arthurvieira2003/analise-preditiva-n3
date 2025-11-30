# Análise Preditiva N3 - Modelo de Predição de Conclusão de Vídeos

Este projeto implementa um modelo preditivo completo para prever se um usuário completará a visualização de um vídeo em uma plataforma de streaming, utilizando dados armazenados em MongoDB.

## Estrutura do Projeto

### Documentação
- `dominio_e_pipeline.md` - Documentação completa do domínio de problema e pipeline de dados
- `instruções.txt` - Instruções da avaliação N3

### Scripts Principais
- `extract_data.py` - Extração de dados do MongoDB
- `preprocess_data.py` - Pré-processamento e preparação dos dados
- `train_models.py` - Treinamento de 3 algoritmos (Random Forest, SVM, XGBoost)
- `evaluate_models.py` - Avaliação com 3 métricas (Accuracy, Precision, Recall)
- `deploy_model.py` - Deploy do modelo usando Pickle e Joblib
- `main.py` - Script principal que executa todo o pipeline

### Dependências
- `requirements.txt` - Lista de dependências Python

## Como Executar

### 1. Instalar Dependências

```bash
pip install -r requirements.txt
```

### 2. Configurar MongoDB

O projeto está configurado para usar o MongoDB remoto:
```
mongodb://admin:guerreirosdacatolica@189.126.105.186:27017
```

Certifique-se de que os dados estão disponíveis no banco `video_streaming_platform`.

### 3. Executar o Pipeline Completo

```bash
python main.py
```

Ou execute cada etapa individualmente:

```bash
# 1. Extrair dados do MongoDB
python extract_data.py

# 2. Pré-processar dados
python preprocess_data.py

# 3. Treinar modelos
python train_models.py

# 4. Avaliar modelos
python evaluate_models.py

# 5. Fazer deploy do modelo
python deploy_model.py
```

## Modelos Implementados

### 1. Random Forest
- Ensemble de árvores de decisão
- Robusto a overfitting
- Boa performance em dados não-lineares

### 2. Support Vector Machine (SVM)
- Classificador baseado em margens
- Eficaz para dados não-lineares com kernel RBF
- Boa generalização

### 3. XGBoost
- Gradient boosting otimizado
- Estado da arte em muitos problemas de classificação
- Alta performance e eficiência

## Métricas de Avaliação

### 1. Accuracy (Acurácia)
- **Definição**: Proporção de predições corretas
- **Fórmula**: (TP + TN) / (TP + TN + FP + FN)
- **Uso**: Mede a capacidade geral do modelo

### 2. Precision (Precisão)
- **Definição**: Proporção de predições positivas que são realmente positivas
- **Fórmula**: TP / (TP + FP)
- **Uso**: Importante quando falsos positivos são custosos

### 3. Recall (Revocação)
- **Definição**: Proporção de casos positivos reais identificados corretamente
- **Fórmula**: TP / (TP + FN)
- **Uso**: Importante quando falsos negativos são custosos

## Pipeline de Dados

### Repositório: MongoDB (Data Lake)

O pipeline completo inclui:

1. **Extração**: Consulta e agregação de dados do MongoDB
2. **Transformação**: Limpeza, feature engineering, codificação
3. **Modelagem**: Treinamento de algoritmos de ML
4. **Avaliação**: Comparação de desempenho
5. **Deploy**: Serialização do modelo para produção

Veja `dominio_e_pipeline.md` para detalhes completos.

## Deploy

O modelo é deployado usando duas tecnologias:

1. **Joblib**: Otimizado para arrays NumPy, mais rápido para modelos scikit-learn
2. **Pickle**: Biblioteca padrão Python, compatível com qualquer objeto Python

Arquivos gerados:
- `deployment/model_package_joblib.joblib`
- `deployment/model_package_pickle.pkl`
- `deployment/inference_example.py` - Exemplo de uso em produção

## Estrutura de Arquivos Gerados

```
analise-preditiva-n3/
├── extracted_data.csv          # Dados extraídos do MongoDB
├── X_train.csv                 # Features de treino
├── X_test.csv                  # Features de teste
├── y_train.csv                 # Labels de treino
├── y_test.csv                  # Labels de teste
├── model_evaluation_results.csv # Resultados da avaliação
├── model_comparison.png        # Gráfico de comparação
├── models/                     # Modelos treinados
│   ├── random_forest_joblib.joblib
│   ├── random_forest_pickle.pkl
│   ├── svm_joblib.joblib
│   ├── svm_pickle.pkl
│   ├── xgboost_joblib.joblib
│   ├── xgboost_pickle.pkl
│   ├── scaler.joblib
│   └── label_encoders.joblib
└── deployment/                 # Pacotes de deploy
    ├── model_package_joblib.joblib
    ├── model_package_pickle.pkl
    └── inference_example.py
```

## Features Utilizadas

- **Features do Usuário**: Total de vídeos assistidos, taxa de conclusão, tempo total assistido
- **Features do Vídeo**: Duração, categoria, popularidade
- **Features da Interação**: Duração assistida, porcentagem assistida, posição
- **Features Temporais**: Hora do dia, dia da semana, fim de semana
- **Features Derivadas**: Taxa de conclusão histórica, idade da conta

## Notas Técnicas

- **Validação**: Cross-validation para ajuste de hiperparâmetros
- **Balanceamento**: Estratificação na divisão treino/teste
- **Preprocessamento**: Normalização e codificação de variáveis categóricas
- **Escalabilidade**: Pipeline preparado para grandes volumes de dados

## Requisitos

- Python 3.8+
- MongoDB (remoto ou local)
- Bibliotecas listadas em `requirements.txt`

## Referências

- Repositório N1 Parte 1: [mongodb_preditiva](https://github.com/arthurvieira2003/mongodb_preditiva)
- Repositório N1 Parte 2: [predictive-analytics-n1](https://github.com/arthurvieira2003/predictive-analytics-n1)

---

## Autores

- Arthur Henrique Tscha Vieira
- Rafael Rodrigues Ferreira de Andrade

**Desenvolvido para a avaliação N3 de Análise Preditiva**
