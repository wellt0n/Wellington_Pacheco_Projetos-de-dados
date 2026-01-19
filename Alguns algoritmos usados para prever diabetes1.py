
#Contexto do Estudo

#Este projeto é uma parte retirada do meu trabalho de conclusão de curso 
#do MBA em Data Science & Analytics (USP/ESALQ). O intuito é investigar a 
#aplicação de modelos de Machine Learning para a predição de diabetes a partir 
#de variáveis clínicas e comportamentais. 

#Considerando o impacto clínico de falsos negativos, a avaliação dos modelos
#prioriza as métricas de recall e F1-score, além da AUC, em detrimento da
#acurácia isolada.
#O estudo considera a variável preditora onde (1 o paciente tem diabetes e 0 ele não tem)

#%% Importando os dados do csv (caminho anonimizado)
import pandas as pd
pd.set_option ("display.max_columns",18)
# Carregando o arquivo CSV enviado
df = pd.read_csv("/Users/xxxxxxxx/Desktop/xxxxxx/xxxx/xxx/diabetes_data.csv", sep = ",")

# Exibindo as primeiras linhas para inspecionar a estrutura da base
df.head()

#%% Mostrando as características das variaveis

df.info()

#%% Análise univariada - Contagem por categoria e percentual representativo 
# para entender a base de dados


for col in df.columns:
    print("\n==============================")
    print(f"VariÃ¡vel: {col}")
    print("------------------------------")
    
    contagem = df[col].value_counts().sort_index()
    percentual = df[col].value_counts(normalize=True).sort_index() * 100
    
    tabela = pd.DataFrame({
        "Quantidade": contagem,
        "Percentual (%)": percentual.round(2)
    })
    
    print(tabela)

#%%

# Predição de Diabetes com Random Forest e XGBoost
# Foco em Recall e F1-score para contexto de saúde


import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier


# Separação entre preditores e variável alvo que se quer prever (o Y)

X = df.drop("Diabetes", axis=1)
y = df["Diabetes"]

# Divisão treino/teste
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)


# MODELO 1 RANDOM FOREST

rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=7,
    min_samples_leaf=30,
    random_state=42
)

rf.fit(X_train, y_train)

# Previsões
y_pred_rf = rf.predict(X_test)
y_prob_rf = rf.predict_proba(X_test)[:, 1]

# Métricas
recall_rf = recall_score(y_test, y_pred_rf)
f1_rf = f1_score(y_test, y_pred_rf)
accuracy_rf = accuracy_score(y_test, y_pred_rf)
auc_rf = roc_auc_score(y_test, y_prob_rf)

print("\n================ RANDOM FOREST ================")
print(f"Recall:    {recall_rf:.3f}")
print(f"F1-score:  {f1_rf:.3f}")
print(f"AcurÃ¡cia:  {accuracy_rf:.3f}")
print(f"AUC:       {auc_rf:.3f}")
print("\nMatriz de ConfusÃ£o:\n", confusion_matrix(y_test, y_pred_rf))
print("\nRelatÃ³rio de ClassificaÃ§Ã£o:\n",
      classification_report(y_test, y_pred_rf, digits=3))


# MODELO 2 XGBOOST (com ajuste de hiperparâmetros)

param_grid_xgb = {
    "n_estimators": [100, 200, 300],
    "max_depth": [5, 7, 9],
    "learning_rate": [0.01, 0.05, 0.1],
    "subsample": [0.8, 0.9, 1.0],
    "colsample_bytree": [0.8, 0.9, 1.0]
}

xgb = XGBClassifier(
    random_state=42,
    eval_metric="logloss"
)

random_search = RandomizedSearchCV(
    xgb,
    param_distributions=param_grid_xgb,
    n_iter=10,
    cv=5,
    scoring="recall",   
    n_jobs=-1,
    random_state=42
)

random_search.fit(X_train, y_train)

best_xgb = random_search.best_estimator_

# Previsões
y_pred_xgb = best_xgb.predict(X_test)
y_prob_xgb = best_xgb.predict_proba(X_test)[:, 1]

# Métricas
recall_xgb = recall_score(y_test, y_pred_xgb)
f1_xgb = f1_score(y_test, y_pred_xgb)
accuracy_xgb = accuracy_score(y_test, y_pred_xgb)
auc_xgb = roc_auc_score(y_test, y_prob_xgb)

print("\n================= XGBOOST =================")
print("Melhores hiperparÃ¢metros:", random_search.best_params_)
print(f"Recall:    {recall_xgb:.3f}")
print(f"F1-score:  {f1_xgb:.3f}")
print(f"AcurÃ¡cia:  {accuracy_xgb:.3f}")
print(f"AUC:       {auc_xgb:.3f}")
print("\nMatriz de ConfusÃ£o:\n", confusion_matrix(y_test, y_pred_xgb))
print("\nRelatÃ³rio de ClassificaÃ§Ã£o:\n",
      classification_report(y_test, y_pred_xgb, digits=3))


# Importância das variáveis (XGBoost)

importances = pd.Series(
    best_xgb.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("Top 10 variÃ¡veis mais importantes (XGBoost):")
print((importances.head(10) * 100).round(2))

#%% Análise do estudo: 

#Por meio desse recorte do estudo, percebe-se que o modelo XGBOOST foi o modelo que
#preveu melhor a ocorrência de diabetes nas métricas avaliadas para a classe 1
