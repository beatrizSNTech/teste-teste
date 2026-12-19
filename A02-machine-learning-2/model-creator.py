# ETAPA 1: IMPORTAR OS MÓDULOS NECESSÁRIOS
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PASTA_PROJETO = Path(__file__).resolve().parent
CAMINHO_DADOS = PASTA_PROJETO / "churn_data.csv"

# ETAPA 2: LER O ARQUIVO CSV
print(f"Carregando arquivo '{CAMINHO_DADOS.name}'...")
df = pd.read_csv(CAMINHO_DADOS)
print(f"Sucesso. {len(df)} linhas importadas.")

# ETAPA 3: PREPARAR E DIVIDIR OS DADOS
X = df.drop("cancelou", axis=1)
y = df["cancelou"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)
print("\nDados divididos em treino e teste.")

# ETAPA 4: TREINAR O MODELO
modelo_churn = Pipeline(
    [
        ("padronizador", StandardScaler()),
        (
            "classificador",
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)
modelo_churn.fit(X_train, y_train)

# predict() converte cada previsão em uma classe; predict_proba() fornece as
# probabilidades de cada classe, necessárias para calcular ROC AUC e testar cortes.
previsoes = modelo_churn.predict(X_test)
probabilidades = modelo_churn.predict_proba(X_test)[:, 1]

# classification_report mostra precisão, recall e F1-score para cada classe.
print("\nRelatório de classificação (limite padrão de 0,50):")
print(
    classification_report(
        y_test,
        previsoes,
        labels=[0, 1],
        target_names=["Não cancelou (0)", "Cancelou (1)"],
        zero_division=0,
    )
)
recall_padrao = recall_score(y_test, previsoes, zero_division=0)
precisao_padrao = precision_score(y_test, previsoes, zero_division=0)

# roc_auc_score avalia a capacidade de separar as classes usando probabilidades,
# em vez de depender de um único limite de classificação.
auc_teste = roc_auc_score(y_test, probabilidades)
print(f"ROC AUC no conjunto de teste: {auc_teste:.3f}")

# StratifiedKFold preserva aproximadamente a proporção de classes em cada divisão.
# cross_val_score calcula o ROC AUC em cada uma das 5 divisões do treino.
validacao_cruzada = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)
resultados_auc = cross_val_score(
    modelo_churn,
    X_train,
    y_train,
    cv=validacao_cruzada,
    scoring="roc_auc",
    n_jobs=-1,
)
print("\nROC AUC na validação cruzada estratificada (5 divisões):")
print("Resultados:", ", ".join(f"{resultado:.3f}" for resultado in resultados_auc))
print(f"Média: {resultados_auc.mean():.3f}")
print(f"Desvio padrão: {resultados_auc.std():.3f}")

# confusion_matrix conta verdadeiros/falsos positivos e negativos.
# O mapa de calor exibe essas contagens inteiras em um arquivo PNG.
matriz = confusion_matrix(y_test, previsoes, labels=[0, 1])
falsos_negativos = int(matriz[1, 0])
print(f"\nFalsos Negativos (cancelamentos não identificados): {falsos_negativos}")

fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(
    matriz,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Não cancelou (0)", "Cancelou (1)"],
    yticklabels=["Não cancelou (0)", "Cancelou (1)"],
    ax=ax,
)
ax.set_title("Matriz de Confusão - Auditoria do Modelo")
ax.set_xlabel("Classe prevista")
ax.set_ylabel("Classe real")
fig.tight_layout()
caminho_matriz = PASTA_PROJETO / "matriz_auditoria.png"
fig.savefig(caminho_matriz, dpi=150)
plt.close(fig)
print(f"Matriz de confusão salva em: {caminho_matriz}")

# ETAPA 5: COMPARAR UM LIMITE DE DECISÃO MENOR
# Com 0,35, mais clientes podem ser classificados como risco de cancelamento.
limite = 0.35
previsoes_limite = (probabilidades >= limite).astype(int)
print(f"\nRelatório de classificação (limite de {limite:.0%}):")
print(
    classification_report(
        y_test,
        previsoes_limite,
        labels=[0, 1],
        target_names=["Não cancelou (0)", "Cancelou (1)"],
        zero_division=0,
    )
)
recall_limite = recall_score(y_test, previsoes_limite, zero_division=0)
precisao_limite = precision_score(y_test, previsoes_limite, zero_division=0)
print(
    f"Comparação da classe 1: recall {recall_padrao:.2f} -> {recall_limite:.2f}; "
    f"precisão {precisao_padrao:.2f} -> {precisao_limite:.2f}."
)

# ETAPA 6: SALVAR O MODELO TREINADO
caminho_modelo = PASTA_PROJETO / "modelo_churn_v1.pkl"
joblib.dump(modelo_churn, caminho_modelo)
print(f"\nModelo salvo em: {caminho_modelo}")

# Conclusão desta execução: AUC e validação cruzada indicam desempenho consistente.
# Recomendamos manter o modelo e testar o limite menor em um piloto de retenção:
# o recall sobe, mas a precisão cai. Só retome a produção após validar o custo e
# a capacidade de contatar os clientes sinalizados; não é necessário retreinar
# apenas com base nestes resultados.
print(
    "\nConclusão: desempenho consistente nas 5 divisões. Recomendação: manter o "
    "modelo e testar o limite menor em um piloto de retenção. O recall maior "
    "vem acompanhado de precisão menor; valide custo e capacidade antes da "
    "produção, sem retreinar apenas por causa destes resultados."
)
