# Trabalho Prático II - Aprendizado de Máquina
Este trabalho implementa dois algoritmos utilizados em aprendizado de máquina: kNN (k-Nearest Neighbors) e k-Means, visando utilizá-los
para estudar técnicas de aprendizado supervisionado e não-supervisionado, respectivamente. Os resultados obtidos por esses algoritmos
foram comparados com os da biblioteca scikit-learn do Python.

## Como executar

Primeiramente instale as dependências:

```powershell
python -m pip install scikit-learn
```

Estando na raíz da pasta do projeto, execute:

```powershell
python experimentos.py
```

Caso deseje salvar o output para analisar eventualmente, use:

```powershell
python experimentos.py | Tee-Object -FilePath <result_file>.txt
```