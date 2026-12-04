# Aprendizado de Máquina Aplicado à Avaliacão de Crédito: Previsão de Inadimplência em Clientes de Cartão de Crédito

## 📌 Sobre o Projeto
Este projeto apresenta o desenvolvimento de modelos preditivos utilizando técnicas de Big Data e Machine Learning para prever a inadimplência de clientes de cartão de crédito em Taiwan. O objetivo principal é auxiliar na gestão de riscos e na formulação de políticas de crédito eficazes, minimizando perdas financeiras para as instituições.

Este trabalho foi desenvolvido como parte da unidade curricular de Análise de Dados e Big Data do Centro Universitário Una.

## 📊 O Dataset
O conjunto de dados utilizado foi obtido do *UCI Machine Learning Repository*. 
* **Registros**: 30.000 clientes.
* **Variáveis**: 25 atributos, incluindo fatores demográficos, limite de crédito, histórico de pagamentos e extratos de contas.
* **Variável Alvo**: `INADIMPLENCIA_PROX_MES` (1 = Inadimplente, 0 = Adimplente).

## 🤖 Modelos e Metodologia
Para lidar com o trade-off entre explicabilidade e performance, foi construído um comitê algorítmico. O pipeline de pré-processamento incluiu One-Hot Encoding, padronização (Z-score), amostragem estratificada (70/30) e balanceamento de classes com Class Weights.

Os modelos avaliados foram:
* **Regressão Logística** (Modelo Baseline e de alta explicabilidade).
* **Random Forest** (Ensemble baseado em Bagging para capturar relações não-lineares).
* **XGBoost** (Estado da arte em Gradient Boosting para alta precisão).

## 🏆 Resultados Principais
* O modelo **Random Forest** consolidou-se com o melhor desempenho global, atingindo um ROC-AUC de **0.7743** e acurácia de **0.7897**.
* A **Regressão Logística**, apesar de um ROC-AUC menor, apresentou a maior sensibilidade (Recall de **0.6379**), identificando mais inadimplentes e mostrando-se uma opção mais conservadora para cenários de crise.
* A análise de *Feature Importance* revelou que a variável `PAY_1` (status do pagamento mais recente) é o previsor mais forte de comportamento financeiro futuro, respondendo por mais de 23% a 30% do peso nos modelos de árvore.

## 👥 Autores
* Arthur R. Looks
* Letícia C. Ferreira
* Vitor D. Soares
* Marco Túlio I. Brandão
* Luciano Jose Da S. Vilela
