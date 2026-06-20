# ============================================================
# Implementação dos algoritmos kNN (k-Nearest Neighbors) e k-Means.
# ============================================================

# ============================================================
# Imports
# ============================================================
import random
from utils import euclidean_distance

# ============================================================
# kNN (k-Nearest Neighbors)
# Baseado na implementação do Geeks for Geeks
# (https://www.geeksforgeeks.org/machine-learning/k-nearest-neighbours/)
# ============================================================
class KNN:
    def __init__(self, k: int):
        self.k = k
        self.training_data = []
        self.training_labels = []

    def fit(self, training_data: list, training_labels: list):
        self.training_data = training_data
        self.training_labels = training_labels

    def _knn_predict(self, test_point: list) -> int:
        """Realiza a previsão para um ponto de teste."""
        distances = [
            (euclidean_distance(train_point, test_point), label)
            for train_point, label in zip(self.training_data, self.training_labels)
        ]
        
        distances.sort(key=lambda x: x[0])
        k_nearest = distances[:self.k]
        votes = [label for _, label in k_nearest]

        predicted_label = self.majority_vote(votes)

        return predicted_label
    
    def majority_vote(self, votes: list) -> int:
        """
        Retorna a classe com maior número de votos entre os k vizinhos.
        Em caso de empate entre as classes 0 e 1, retorna a classe 0.
        """
        count_0 = votes.count(0)
        count_1 = votes.count(1)
        return 1 if count_1 > count_0 else 0

    def predict(self, test_data: list) -> list:
        """
        Implementação do kNN. Aplica a previsão para a tabela dada.
        Usada para classificar se a carreira de um jogador vai durar pelo menos 5 anos na liga ou não (predições).
        """
        predictions = []
        
        for test_point in test_data:
            prediction = self._knn_predict(test_point)
            predictions.append(prediction)
            
        return predictions

# ============================================================
# k-Means
# Baseado no pseudocódigo da Wikipedia (https://en.wikipedia.org/wiki/K-means_clustering)
# ============================================================
class KMeans:
    def __init__(self, k: int, max_iterations: int = 300):
        self.k = k
        self.max_iterations = max_iterations
        self.centroids = []
        self.clusters = []

    def _init_centroids(self, data: list) -> list:
        """
        Inicializa os centróides para o algoritmo k-Means.
        Seleciona aleatoriamente k pontos do conjunto como centróides iniciais.
        """
        centroids = random.sample(data, self.k)
        return centroids

    def _assign_clusters(self, data: list) -> list:
        """
        Atribui cada jogador ao cluster com o centróide mais próximo.
        """
        clusters = [[] for _ in range(len(self.centroids))]
        
        for point in data:
            distances = [euclidean_distance(point, centroid) for centroid in self.centroids]
            closest_centroid_id = distances.index(min(distances))
            clusters[closest_centroid_id].append(point)
        
        return clusters

    def _update_centroids(self, data: list) -> list:
        """
        Atualiza os centróides calculando a média dos pontos de dados em cada cluster.
        """
        new_centroids = []
        
        for cluster in self.clusters:
            if cluster:
                new_centroid = [sum(coluna) / len(cluster) for coluna in zip(*cluster)]
                new_centroids.append(new_centroid)
            else:
                new_centroids.append(random.choice(data))
        
        return new_centroids

    def _is_converged(self, old_centroids: list, new_centroids: list) -> bool:
        """
        Verifica se os centróides pararam de mudar, indicando que o algoritmo convergiu.
        """
        return old_centroids == new_centroids

    def fit(self, data: list) -> tuple:
        """
        Implementação do algoritmo k-Means para clustering.
        Agrupar os jogadores em diferentes conjuntos (clusters)
        usando apenas os atributos das amostra.
        
        O número máximo de iterações é baseado no default da scikit-learn.
        Fonte: (https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html).
        """
        self.centroids = self._init_centroids(data)
        
        for _ in range(self.max_iterations):
            self.clusters = self._assign_clusters(data)
            new_centroids = self._update_centroids(data)
            
            if self._is_converged(self.centroids, new_centroids): break
            
            self.centroids = new_centroids
        
        return self.clusters, self.centroids

    def evaluate_kmeans(self, data: list, labels: list) -> dict:
        """
        Conta a distribuição e a proporção percentual das classes reais (0 e 1) dentro de cada cluster, i.e.,
        quantos jogadores de carreira curta (0) e longa (1) existem em cada cluster.
        
        Ou seja, dado os k conjuntos, valida quantos jogadores desse conjunto
        tem carreira curta e quantos tem carreira longa, usando a coluna TARGET_5Yrs
        como gabarito de corretude.
        """
        count_clusters = {i: {0: 0, 1: 0} for i in range(len(self.centroids))}
        
        for point, label in zip(data, labels):
            distances = [euclidean_distance(point, centroid) for centroid in self.centroids]
            closest_centroid_id = distances.index(min(distances))
            count_clusters[closest_centroid_id][label] += 1

        # Cria um novo dicionário contendo as contagens e as proporções formatadas
        structured_results = {}
        for cluster_id, counts in count_clusters.items():
            total = counts[0] + counts[1]
            
            if total > 0:
                pct_0 = (counts[0] / total) * 100
                pct_1 = (counts[1] / total) * 100
            else:
                pct_0 = 0.0
                pct_1 = 0.0
                
            structured_results[cluster_id] = {
                'count_0': counts[0],
                'count_1': counts[1],
                'pct_0': pct_0,
                'pct_1': pct_1,
                'total': total
            }

        return structured_results
