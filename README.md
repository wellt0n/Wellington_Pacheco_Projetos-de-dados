# Predição de Diabetes com Machine Learning

Este projeto tem como objetivo prever a ocorrência de diabetes a partir de
variáveis clínicas e comportamentais, utilizando modelos de Machine Learning
supervisionados.

O estudo foi desenvolvido no contexto de um Trabalho de Conclusão de Curso
(TCC) do MBA em Data Science & Analytics (USP/ESALQ).

## Objetivo
Investigar o desempenho de diferentes algoritmos de Machine Learning na
predição de diabetes, com ênfase em métricas sensíveis ao contexto clínico.

## Modelos Utilizados
- Random Forest
- XGBoost
- Rede Neural (TensorFlow / Keras)

## Metodologia
1. Análise exploratória inicial baseada na distribuição de frequência das variáveis.
2. Separação dos dados em conjuntos de treino (70%) e teste (30%).
3. Normalização das variáveis para o modelo de Rede Neural.
4. Treinamento dos modelos supervisionados.
5. Ajuste de hiperparâmetros para modelos baseados em árvores.
6. Avaliação dos modelos com foco em Recall, F1-score e AUC.
7. Análise da importância das variáveis no melhor modelo.

## Métricas de Avaliação
- Recall  
- F1-score  
- AUC (Área sob a Curva ROC)  

As métricas de recall e F1-score foram priorizadas devido ao maior custo
associado a falsos negativos em problemas de saúde.

## Estrutura do Projeto
