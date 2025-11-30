# Domínio de Problema e Pipeline de Dados

## a) Domínio de Problema

### Plataforma de Streaming de Vídeos

O domínio de problema consiste em uma **plataforma de streaming de vídeos** que oferece conteúdo em diversas categorias para usuários cadastrados. O objetivo é desenvolver um modelo preditivo capaz de **prever se um usuário completará a visualização de um vídeo** (classificação binária: completou ou não completou).

### Problema de Negócio

A predição de conclusão de vídeos é crucial para:
- **Personalização de conteúdo**: Recomendar vídeos com maior probabilidade de serem completados
- **Otimização de engajamento**: Aumentar a taxa de retenção dos usuários
- **Análise de comportamento**: Entender padrões de consumo de conteúdo
- **Estratégia de negócio**: Melhorar métricas de sucesso da plataforma

### Variável Alvo

A variável alvo é **`completed`** (booleana), que indica se o usuário assistiu ao vídeo até o final (100% da duração).

## b) Pipeline de Dados

### Repositório de Dados: MongoDB (NoSQL)

O repositório escolhido é um **Data Lake** implementado com **MongoDB**, um banco de dados NoSQL orientado a documentos. O MongoDB armazena dados não estruturados e semi-estruturados de forma flexível, permitindo evolução do schema conforme necessário.

### Estrutura do Pipeline

```
┌─────────────────┐
│   MongoDB       │  ← Repositório de Dados (Data Lake)
│   (Data Lake)   │     - Coleções: users, videos, watch_history, categories
└────────┬────────┘
         │
         │ Extração
         ▼
┌─────────────────┐
│  Extração de    │  ← Script: extract_data.py
│  Dados          │     - Conecta ao MongoDB
│                 │     - Consulta coleções relacionadas
│                 │     - Junta dados de múltiplas coleções
└────────┬────────┘
         │
         │ Transformação
         ▼
┌─────────────────┐
│  Pré-processamento│ ← Script: preprocess_data.py
│  de Dados       │     - Limpeza de dados
│                 │     - Feature engineering
│                 │     - Codificação de variáveis categóricas
│                 │     - Normalização/Standardização
│                 │     - Divisão treino/teste
└────────┬────────┘
         │
         │ Modelagem
         ▼
┌─────────────────┐
│  Treinamento    │  ← Script: train_models.py
│  de Modelos     │     - Random Forest
│                 │     - Support Vector Machine (SVM)
│                 │     - XGBoost
└────────┬────────┘
         │
         │ Avaliação
         ▼
┌─────────────────┐
│  Avaliação      │  ← Script: evaluate_models.py
│  de Modelos     │     - Accuracy
│                 │     - Precision
│                 │     - Recall
└────────┬────────┘
         │
         │ Deploy
         ▼
┌─────────────────┐
│  Deploy         │  ← Script: deploy_model.py
│  do Modelo      │     - Serialização (Pickle/Joblib)
│                 │     - Modelo final salvo
└─────────────────┘
```

### Elementos do Pipeline

#### 1. **Repositório de Dados (MongoDB - Data Lake)**
   - **Descrição**: Banco de dados NoSQL que armazena dados brutos em formato de documentos JSON
   - **Coleções principais**:
     - `users`: Informações dos usuários (email, username, perfil)
     - `videos`: Metadados dos vídeos (título, duração, categoria, URL)
     - `watch_history`: Histórico de visualizações (usuário, vídeo, duração assistida, completou)
     - `categories`: Categorias de vídeos disponíveis
   - **Vantagens**: Flexibilidade de schema, escalabilidade horizontal, suporte a relacionamentos via referências

#### 2. **Extração de Dados**
   - **Descrição**: Processo de consulta e recuperação de dados do MongoDB
   - **Tecnologia**: PyMongo (driver Python para MongoDB)
   - **Ações**:
     - Conecta ao servidor MongoDB
     - Realiza agregações para juntar dados de múltiplas coleções
     - Extrai features relevantes para o modelo
     - Exporta dados em formato estruturado (DataFrame Pandas)

#### 3. **Pré-processamento de Dados**
   - **Descrição**: Transformação e preparação dos dados para modelagem
   - **Etapas**:
     - **Limpeza**: Remoção de valores nulos, tratamento de outliers
     - **Feature Engineering**: Criação de novas variáveis (ex: taxa de conclusão, tempo médio por categoria)
     - **Codificação**: Transformação de variáveis categóricas em numéricas (One-Hot Encoding, Label Encoding)
     - **Normalização**: Padronização de features numéricas (StandardScaler)
     - **Divisão**: Separação em conjuntos de treino (80%) e teste (20%)

#### 4. **Treinamento de Modelos**
   - **Descrição**: Aplicação de algoritmos de machine learning para aprender padrões
   - **Algoritmos utilizados**:
     - **Random Forest**: Ensemble de árvores de decisão, robusto a overfitting
     - **SVM (Support Vector Machine)**: Classificador baseado em margens, eficaz para dados não-lineares
     - **XGBoost**: Gradient boosting otimizado, estado da arte em muitos problemas
   - **Validação**: Cross-validation para ajuste de hiperparâmetros

#### 5. **Avaliação de Modelos**
   - **Descrição**: Medição do desempenho dos modelos usando métricas apropriadas
   - **Métricas utilizadas**:
     - **Accuracy**: Proporção de predições corretas
     - **Precision**: Proporção de predições positivas que são realmente positivas
     - **Recall**: Proporção de casos positivos reais que foram identificados corretamente
   - **Comparação**: Análise comparativa entre os três algoritmos

#### 6. **Deploy do Modelo**
   - **Descrição**: Serialização e empacotamento do modelo treinado para uso em produção
   - **Tecnologias**: Pickle e Joblib (bibliotecas Python para serialização)
   - **Artefatos gerados**:
     - Modelo serializado (.pkl ou .joblib)
     - Preprocessador serializado (scaler, encoders)
     - Script de inferência para uso em produção

### Fluxo de Dados

1. **Dados brutos** são armazenados no MongoDB em formato de documentos
2. **Extração** consulta e agrega dados de múltiplas coleções
3. **Transformação** prepara os dados para modelagem
4. **Modelagem** treina algoritmos de ML
5. **Avaliação** compara desempenho dos modelos
6. **Deploy** serializa o melhor modelo para uso em produção

### Features Utilizadas

- **Features do Usuário**: Número de vídeos assistidos, taxa média de conclusão, tempo total assistido
- **Features do Vídeo**: Duração, categoria, número total de visualizações
- **Features da Interação**: Duração assistida, posição inicial, dispositivo utilizado
- **Features Temporais**: Hora do dia, dia da semana
- **Features Derivadas**: Taxa de conclusão histórica do usuário, popularidade do vídeo

