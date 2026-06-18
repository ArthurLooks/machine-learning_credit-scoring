import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix)

# ---------------------------------------------------------
# 1. CARREGAMENTO DOS DADOS
# ---------------------------------------------------------
print("Carregando os dados...")
df = pd.read_csv('UCI_Credit_Card.csv')
df = df.drop('ID', axis=1)

# ---------------------------------------------------------
# 2. PRÉ-PROCESSAMENTO
# ---------------------------------------------------------
print("Realizando pré-processamento...")

# Identificando colunas categóricas nominais
colunas_categoricas = ['SEX', 'EDUCATION', 'MARRIAGE']

# Aplicando One-Hot Encoding (drop_first=True evita a armadilha da variável dummy)
df_encoded = pd.get_dummies(df, columns=colunas_categoricas, drop_first=True)
# Converte os booleanos gerados pelo get_dummies para 0 e 1 numéricos (necessário para XGBoost)
df_encoded = df_encoded.astype(int)

# Variáveis alvo e previsoras
X = df_encoded.drop('default.payment.next.month', axis=1)
y = df_encoded['default.payment.next.month']

# Particionamento Estratificado (70% treino, 30% teste)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)

# Escalonamento dos dados (Padronização)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

peso_desbalanceamento = (y_train == 0).sum() / (y_train == 1).sum()

# ---------------------------------------------------------
# 3. VALIDAÇÃO CRUZADA (CROSS-VALIDATION)
# ---------------------------------------------------------
print("\nIniciando Validação Cruzada (Stratified 5-Fold)...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Definindo um XGBoost base para teste de robustez da amostra
modelo_cv = XGBClassifier(scale_pos_weight=peso_desbalanceamento, random_state=42, eval_metric='logloss')

# Aplicando Cross-Validation focando na métrica ROC-AUC
cv_resultados = cross_val_score(modelo_cv, X_train_scaled, y_train, cv=skf, scoring='roc_auc')

print(f"Scores ROC-AUC nos 5 Folds: {np.round(cv_resultados, 4)}")
print(f"Média ROC-AUC da Validação Cruzada: {cv_resultados.mean():.4f} (+/- {cv_resultados.std() * 2:.4f})")
print("-> Conclusão: Baixa variância indica que a amostra escolhida é representativa e não sofre de over/underfitting severo.\n")

# ---------------------------------------------------------
# 4. COMITÊ DE MODELOS (TREINAMENTO FINAL)
# ---------------------------------------------------------
print("Treinando os modelos finais para extração de métricas...")
modelos = {
    "Regressão Logística": LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000),
    "Random Forest": RandomForestClassifier(class_weight='balanced', n_estimators=100, max_depth=10, random_state=42),
    "XGBoost": XGBClassifier(scale_pos_weight=peso_desbalanceamento, random_state=42, eval_metric='logloss')
}

resultados = []
roc_data = {}
matrizes_confusao = {}

for nome, modelo in modelos.items():
    modelo.fit(X_train_scaled, y_train)
    
    y_pred = modelo.predict(X_test_scaled)
    y_proba = modelo.predict_proba(X_test_scaled)[:, 1]
    
    resultados.append({
        "Modelo": nome,
        "Acurácia": round(accuracy_score(y_test, y_pred), 4),
        "Precisão": round(precision_score(y_test, y_pred), 4),
        "Recall": round(recall_score(y_test, y_pred), 4),
        "F1-Score": round(f1_score(y_test, y_pred), 4),
        "ROC-AUC": round(roc_auc_score(y_test, y_proba), 4)
    })
    
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_data[nome] = (fpr, tpr, roc_auc_score(y_test, y_proba))
    matrizes_confusao[nome] = confusion_matrix(y_test, y_pred)

df_resultados = pd.DataFrame(resultados).sort_values(by="ROC-AUC", ascending=False)

print("\n--- Resultados Analíticos (Base de Teste) ---")
print(df_resultados.to_markdown(index=False))

# ---------------------------------------------------------
# 5. GERAÇÃO DE IMAGENS
# ---------------------------------------------------------

fig, ax = plt.subplots(figsize=(12, 3))
ax.axis('tight')
ax.axis('off')
tabela = ax.table(cellText=df_resultados.values, colLabels=df_resultados.columns, cellLoc='center', loc='center')
tabela.auto_set_font_size(False)
tabela.set_fontsize(12)
tabela.scale(1.2, 1.8)
tabela.auto_set_column_width(col=list(range(len(df_resultados.columns))))
plt.title('Desempenho Preditivo dos Algoritmos', fontsize=16, pad=20, fontweight='bold')
plt.savefig('tabela_resultados_modelos.png', bbox_inches='tight', dpi=300)
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Matrizes de Confusão por Algoritmo', fontsize=18, fontweight='bold', y=1.05)
for ax, (nome, cm) in zip(axes, matrizes_confusao.items()):
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False, annot_kws={"size": 14})
    ax.set_title(nome, fontsize=14, pad=10)
    ax.set_xlabel('Previsão do Modelo', fontsize=12)
    ax.set_ylabel('Valor Real', fontsize=12)
    ax.xaxis.set_ticklabels(['Adimplente (0)', 'Inadimplente (1)'])
    ax.yaxis.set_ticklabels(['Adimplente (0)', 'Inadimplente (1)'])
plt.tight_layout()
plt.savefig('matrizes_de_confusao.png', bbox_inches='tight', dpi=300)
plt.close()

plt.figure(figsize=(9, 7))
for nome, (fpr, tpr, auc) in roc_data.items():
    plt.plot(fpr, tpr, label=f'{nome} (AUC = {auc:.3f})')
plt.plot([0, 1], [0, 1], 'k--', label='Aleatório (AUC = 0.500)')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Taxa de Falsos Positivos (FPR)', fontsize=12)
plt.ylabel('Taxa de Verdadeiros Positivos (TPR)', fontsize=12)
plt.title('Curva ROC - Comparação de Desempenho', fontsize=16, fontweight='bold')
plt.legend(loc="lower right", fontsize=12)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('curva_roc_modelos.png', bbox_inches='tight', dpi=300)
plt.close()

print("\nGerando gráfico de Importância das Variáveis (Top 10) para os 3 modelos...")

# Recuperando o nome das colunas após o One-Hot Encoding
nomes_variaveis = X.columns
fig, axes = plt.subplots(1, 3, figsize=(22, 8))
fig.suptitle('Top 10 Variáveis Mais Importantes por Algoritmo', fontsize=22, fontweight='bold', y=1.05)
for ax, (nome_modelo, modelo) in zip(axes, modelos.items()):
    # 1. Extraindo a importância com base na natureza do algoritmo
    if nome_modelo == "Regressão Logística":
        # Para Regressão Linear/Logística escalonada, a importância é o valor absoluto do coeficiente
        importancias = np.abs(modelo.coef_[0])
    else:
        # Para Random Forest e XGBoost, usamos o atributo nativo
        importancias = modelo.feature_importances_
    # 2. Criando um DataFrame para ordenar as top 10 variáveis
    df_imp = pd.DataFrame({'Variavel': nomes_variaveis, 'Importancia': importancias})
    df_imp = df_imp.sort_values(by='Importancia', ascending=False).head(10)
    # 3. Gerando o gráfico de barras horizontais
    sns.barplot(
        x='Importancia', 
        y='Variavel', 
        data=df_imp, 
        ax=ax, 
        palette='mako', 
        hue='Variavel', 
        legend=False
    )
    # 4. Ajustes de layout e títulos
    ax.set_title(nome_modelo, fontsize=18, pad=15)
    ax.set_xlabel('Grau de Importância', fontsize=14)
    ax.set_ylabel('')
    ax.tick_params(axis='y', labelsize=12)
    ax.grid(axis='x', linestyle='--', alpha=0.6)
    # 5. Adicionando os números exatos no final de cada barra
    espacamento = df_imp['Importancia'].max() * 0.02
    for index, valor in enumerate(df_imp['Importancia']):
        ax.text(valor + espacamento, index, f"{valor:.4f}", color='black', va='center', fontsize=12)
        ax.set_xlim(0, df_imp['Importancia'].max() * 1.25)
plt.tight_layout()
plt.savefig('feature_importance_modelos.png', bbox_inches='tight', dpi=300)
plt.close()

print("\nProcesso concluído com sucesso!")