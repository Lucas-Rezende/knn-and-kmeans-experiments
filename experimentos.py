# ============================================================
# Imports e Configs
# ============================================================
# Externos
import random, warnings
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score,
                             recall_score, f1_score)

# Importando nossa implementação
from algorithms import KNN, KMeans

from utils import (read_data_from_table, get_features, get_target_column,
                   get_minmax_parameters, normalization, euclidean_distance)

# Ignorar avisos comuns do scikit-learn
warnings.filterwarnings('ignore')

ATTRIBUTES_NAMES = [
    'GP', 'MIN', 'PTS', 'FGM', 'FGA', 'FG%', '3PMade', '3PA', '3P%',
    'FTM', 'FTA', 'FT%', 'OREB', 'DREB', 'REB', 'AST', 'STL', 'BLK', 'TOV'
]
KMEANS_RANDOM_SEED = 42

# ============================================================
# Experimentos (sklearn)
# ============================================================
def evaluate_sklearn_kmeans(y_true, cluster_labels, k):
    """
    Função auxiliar para contar as classes reais e calcular proporções dentro de cada
    cluster do scikit-learn, simulando o comportamento da função evaluate_kmeans.
    """
    count_clusters = {i: {0: 0, 1: 0} for i in range(k)}
    for cluster_idx, true_label in zip(cluster_labels, y_true):
        count_clusters[cluster_idx][true_label] += 1
    
    structured_results = {}
    for cluster_id, counts in count_clusters.items():
        total = counts[0] + counts[1]
        pct_0 = (counts[0] / total) * 100 if total > 0 else 0.0
        pct_1 = (counts[1] / total) * 100 if total > 0 else 0.0
        
        structured_results[cluster_id] = {
            'count_0': counts[0],
            'count_1': counts[1],
            'pct_0': pct_0,
            'pct_1': pct_1,
            'total': total
        }
    return structured_results

def carregamento_e_pre_processamento():
    """
    Função auxiliar para carregar os dados do csv e separa-los.
    """
    try:
        train_data_raw = read_data_from_table("data/nba_treino.csv")
        test_data_raw = read_data_from_table("data/nba_teste.csv")
    except FileNotFoundError:
        print("Erro: Certifique-se de que 'nba_treino.csv' e 'nba_teste.csv' estão no caminho correto.")
        return

    # Separar as features (X) e a variável resposta (y)
    y_train = get_target_column(train_data_raw)
    y_test = get_target_column(test_data_raw)
    
    X_train_unscaled = get_features(train_data_raw)
    X_test_unscaled = get_features(test_data_raw)

    return X_train_unscaled, y_train, X_test_unscaled, y_test

def experimento_kNN_custom(X_train, y_train, X_test, y_test, k):
    knn_custom = KNN(k=k)
    knn_custom.fit(X_train, y_train)
    y_pred_custom = knn_custom.predict(X_test)
    
    print("\n[Implementação Customizada]")
    print("Matriz de Confusão:")
    print(confusion_matrix(y_test, y_pred_custom))
    print(f"Acurácia:  {accuracy_score(y_test, y_pred_custom):.4f}")
    print(f"Precisão:  {precision_score(y_test, y_pred_custom, zero_division=0):.4f}")
    print(f"Revocação: {recall_score(y_test, y_pred_custom, zero_division=0):.4f}")
    print(f"F1-Score:  {f1_score(y_test, y_pred_custom, zero_division=0):.4f}")

    return y_pred_custom

def experimento_kNN_sklearn(X_train, y_train, X_test, y_test, k):
    knn_sklearn = KNeighborsClassifier(n_neighbors=k)
    knn_sklearn.fit(X_train, y_train)
    y_pred_sklearn = knn_sklearn.predict(X_test)
    
    print("\n[Scikit-Learn]")
    print("Matriz de Confusão:")
    print(confusion_matrix(y_test, y_pred_sklearn))

    print(f"Acurácia:  {accuracy_score(y_test, y_pred_sklearn):.4f}")
    print(f"Precisão:  {precision_score(y_test, y_pred_sklearn, zero_division=0):.4f}")
    print(f"Revocação: {recall_score(y_test, y_pred_sklearn, zero_division=0):.4f}")
    print(f"F1-Score:  {f1_score(y_test, y_pred_sklearn, zero_division=0):.4f}")
    print("-" * 30)

    return y_pred_sklearn.tolist()

def print_centroids(centroids):
    """
    Reporta o valor obtido para os centróides de cada agrupamento.
    """
    print("\nCentróides normalizados:")
    for cluster_id, centroid in enumerate(centroids):
        print(f"Cluster {cluster_id}:")
        for feature_name, value in zip(ATTRIBUTES_NAMES, centroid):
            print(f"  {feature_name:<7} = {float(value):.6f}")

def experimentos_k_means_custom(X_all, y_all, k):
    random.seed(KMEANS_RANDOM_SEED)

    kmeans_custom = KMeans(k=k, max_iterations=300)
    _, centroids_custom = kmeans_custom.fit(X_all)
    eval_custom = kmeans_custom.evaluate_kmeans(X_all, y_all)
    
    print("\n[Implementação Customizada]")
    print(f"{'Cluster':<10} | {'Classe 0 (Curta)':<18} | {'Classe 1 (Longa)':<18} | {'Proporção (0 / 1)':<22}")
    print("-" * 75)
    for cluster_id, res in eval_custom.items():
        print(f"Cluster {cluster_id:<2} | {res['count_0']:<6} (total)    | {res['count_1']:<6} (total)    | {res['pct_0']:.1f}% / {res['pct_1']:.1f}%")

    print_centroids(centroids_custom)

def experimentos_k_means_sklearn(X_all, y_all, k):
    # random_state fixado para reprodutibilidade dos resultados da lib
    kmeans_sklearn = SklearnKMeans(n_clusters=k, max_iter=300, random_state=42, n_init=10)
    kmeans_sklearn.fit(X_all)
    
    eval_sklearn = evaluate_sklearn_kmeans(y_all, kmeans_sklearn.labels_, k)
    centroids_sklearn = kmeans_sklearn.cluster_centers_

    print("\n[Scikit-Learn]")
    print(f"{'Cluster':<10} | {'Classe 0 (Curta)':<18} | {'Classe 1 (Longa)':<18} | {'Proporção (0 / 1)':<22}")
    print("-" * 75)
    for cluster_id, res in eval_sklearn.items():
        print(f"Cluster {cluster_id:<2} | {res['count_0']:<6} (total)    | {res['count_1']:<6} (total)    | {res['pct_0']:.1f}% / {res['pct_1']:.1f}%") 

    print_centroids(centroids_sklearn)
    print("-" * 30)

# ============================================================
# Lógica principal
# ============================================================
def main():
    # Carregar dados
    X_train_unscaled, y_train, X_test_unscaled, y_test = carregamento_e_pre_processamento()

    # ----------------------------------------------------
    # Experimentos Knn
    # ----------------------------------------------------

    # Nossa implementação - (normalização customizada)
    min_train, max_train = get_minmax_parameters(X_train_unscaled)
    X_train_custom = normalization(X_train_unscaled, min_train, max_train)
    X_test_custom = normalization(X_test_unscaled, min_train, max_train)

    scaler_knn = MinMaxScaler()
    # No sklearn, a boa prática é "aprender" o min/max no treino e apenas aplicar no teste
    X_train_reference = scaler_knn.fit_transform(X_train_unscaled).tolist()
    X_test_reference = scaler_knn.transform(X_test_unscaled).tolist()

    max_scaling_difference = max(
        abs(custom_value - reference_value)
        for custom_row, reference_row in zip(
            X_train_custom + X_test_custom,
            X_train_reference + X_test_reference
        )
        for custom_value, reference_value in zip(
            custom_row,
            reference_row
        )
    )

    if max_scaling_difference > 1e-12:
        raise ValueError("A normalização customizada divergiu do MinMaxScaler.")

    print("Normalização Min-Max validada contra o sklearn. "f"Maior diferença: {max_scaling_difference:.2e}")

    # Uso dos mesmos dados normalizados
    X_train_sklearn = X_train_custom
    X_test_sklearn = X_test_custom

    print("\n" + "="*60)
    print("EXPERIMENTOS: k-Nearest Neighbors (kNN)")
    print("="*60)

    # Testes para diferents ks
    k_values_knn = [2, 10, 13, 23, 50]
    
    for k in k_values_knn:
        print(f"\n--- Resultados para k = {k} ---")
        custom_predictions = experimento_kNN_custom(X_train_custom, y_train, X_test_custom, y_test, k)
        sklearn_predictions = experimento_kNN_sklearn(X_train_sklearn, y_train, X_test_sklearn, y_test, k)

        different_predictions = sum(
            custom != sklearn
            for custom, sklearn in zip(
                custom_predictions,
                sklearn_predictions
            )
        )
        print("Predições diferentes entre as implementações: "f"{different_predictions} de {len(y_test)}")

    # ----------------------------------------------------
    # Experimentos K-means
    # ----------------------------------------------------

    # Para o k-Means customizado
    X_all_unscaled = X_train_unscaled + X_test_unscaled
    X_all_custom = normalization(X_all_unscaled)
    y_all = y_train + y_test

    scaler_kmeans = MinMaxScaler()
    X_all_reference = scaler_kmeans.fit_transform(X_all_unscaled).tolist()
    max_kmeans_scaling_difference = max(
        abs(custom_value - reference_value)
        for custom_row, reference_row in zip(
            X_all_custom,
            X_all_reference
        )
        for custom_value, reference_value in zip(
            custom_row,
            reference_row
        )
    )

    if max_kmeans_scaling_difference > 1e-12:
        raise ValueError("A normalização do k-Means divergiu do MinMaxScaler.")

    X_all_sklearn = X_all_custom

    print("\n\n" + "="*60)
    print("EXPERIMENTOS: k-Means")
    print("="*60)
    
    k_values_kmeans = [2, 3]
    
    for k in k_values_kmeans:
        print(f"\n--- Resultados para k = {k} agrupamentos ---")
        experimentos_k_means_custom(X_all_custom, y_all, k)
        experimentos_k_means_sklearn(X_all_sklearn, y_all, k)

if __name__ == "__main__":
    main()