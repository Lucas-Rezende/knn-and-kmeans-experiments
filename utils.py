# ============================================================
# Implementação de funções auxiliares não diretamente relacionadas
# aos algoritmos. Usadas para leitura, normalização e cálculo de
# distâncias e outras operações auxiliares.
# ============================================================

# ============================================================
# Imports
# ============================================================
import csv

# ============================================================
# Definições
# ============================================================
TARGET_5Yrs = -1 # Assumindo que sempre será a última coluna da tabela.

# ============================================================
# Utils
# ============================================================
def read_data_from_table(file_path: str) -> list:
    """
    Lê uma tabela (.csv) no formato:
    GP,MIN,PTS,FGM,FGA,FG%,3PMade,3PA,3P%,FTM,FTA,FT%,OREB,DREB,REB,AST,STL,BLK,TOV,TARGET_5Yrs
    
    Sendo cada uma destas acima uma coluna da tabela e cada linha representando um jogador.
    O arquivo esperado é um CSV.
    
    Os dados são armazenados em uma lista de listas [Matriz].
    """
    if not file_path.endswith('.csv'):
        raise ValueError("O arquivo esperado é um CSV. Não utilize outros formatos.")
    
    players_data = []
    with open(file_path, mode='r', encoding='utf-8') as file:
        table_data = csv.reader(file)
        header = next(table_data)
        index_to_ignore = header.index('TARGET_5Yrs')
             
        for row in table_data:
            if not row: continue
            
            texto_features = row[:index_to_ignore] + row[index_to_ignore + 1:]
            numeric_features = [
                float(val) if val.strip() else 0.0 
                for val in texto_features
            ]
            target = int(row[index_to_ignore])
            players_data.append(numeric_features + [target])
            
    return players_data

def get_target_column(data: list) -> list:
    """
    Dada a tabela (lista de listas) de dados, extrai a coluna TARGET_5Yrs, assumindo que
    ela é a última coluna da tabela, retornando uma lista contendo os valores dessa coluna.
    A variável TARGET_5Yrs é a variável resposta de interesse no uso deste conjunto de dados.
    """
    return [int(row[TARGET_5Yrs]) for row in data]

def get_features(data: list) -> list:
    """
    Dada a tabela de dados, extrai apenas as colunas atributos das amostras, ou seja, todas
    as colunas exceto a última (TARGET_5Yrs).
    """
    return [row[:-1] for row in data]

def get_minmax_parameters(data: list) -> tuple:
    """
    Calcula os valores mínimo e máximo de cada atributo.
    """
    if not data:
        return [], []

    num_features = len(data[0])
    min_values = [min(row[i] for row in data) for i in range(num_features)]
    max_values = [max(row[i] for row in data) for i in range(num_features)]

    return min_values, max_values

def normalization(data: list, min_values: list = None, max_values: list = None) -> list:
    """
    Normaliza os dados da tabela usando Min-Max Scaling e retorna a tabela normalizada.
    A normalização é feita para cada coluna (exceto a coluna TARGET_5Yrs) usando a fórmula:
    normalized_value = (value - min_value) / (max_value - min_value)
    Quando min_values e max_values são informados, eles são reutilizados.
    Caso contrário, os parâmetros são calculados a partir dos próprios dados.
    """
    if not data: return data

    if min_values is None or max_values is None:
        min_values, max_values = get_minmax_parameters(data)

    num_features = len(data[0])

    if len(min_values) != num_features or len(max_values) != num_features:
        raise ValueError("Os parâmetros Min-Max devem possuir um valor por atributo.")

    normalized_data = []
    for row in data:
        normalized_row = []
        for i in range(num_features):
            if max_values[i] != min_values[i]:
                normalized_value = (row[i] - min_values[i]) / (max_values[i] - min_values[i])
            else:
                normalized_value = 0.0
            normalized_row.append(normalized_value)
        
        normalized_data.append(normalized_row)

    return normalized_data

def euclidean_distance(player1: list, player2: list) -> float:
    """
    Calcula a distância euclidiana entre dois jogadores (listas de características).
    OBS: Podemos usar outras métricas de distância (https://www.ibm.com/br-pt/think/topics/knn)
    """
    if len(player1) != len(player2):
        raise ValueError("Os jogadores são comparáveis SSE possuem o mesmo número de características.")
    
    return sum((p1 - p2) ** 2 for p1, p2 in zip(player1, player2)) ** 0.5

def print_table(data: list):
    """
    Imprime em formato de tabela.
    """
    for row in data:
        print("\t".join(f"{val:.2f}" if isinstance(val, float) else str(val) for val in row))
