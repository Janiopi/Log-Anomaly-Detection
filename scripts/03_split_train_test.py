"""Divide los datos en conjuntos de entrenamiento y prueba (80/20)."""
import json
import random
from sklearn.model_selection import train_test_split

random.seed(42)  # D6: Reproducibilidad

def split_dataset(input_path, output_dir, dataset_name):
    print(f"\n=== Procesando {dataset_name} ===")
    with open(input_path) as f:
        data = json.load(f)

    # Separar normales y anómalos
    normal = [d for d in data if d['Label'] == 0]
    anomaly = [d for d in data if d['Label'] == 1]

    print(f"Total: {len(data):,} | Normales: {len(normal):,} | Anomalías: {len(anomaly):,}")

    # Split estratificado 80/20
    # Para modelos NO supervisados: train solo con normales
    train_normal, test_normal = train_test_split(normal, test_size=0.2, random_state=42)
    test_anomaly = anomaly  # todas a test

    # Conjuntos finales
    train = train_normal  # Solo normales para entrenamiento no supervisado
    test = test_normal + test_anomaly
    random.shuffle(test)

    print(f"Train (solo normales): {len(train):,}")
    print(f"Test: {len(test):,} ({len(test_anomaly):,} anomalías)")

    # Guardar
    with open(f'{output_dir}/{dataset_name}_train.json', 'w') as f:
        json.dump(train, f)
    with open(f'{output_dir}/{dataset_name}_test.json', 'w') as f:
        json.dump(test, f)

    print(f"Splits guardados en {output_dir}/")

split_dataset('data/sequences/HDFS_sequences.json', 'data/sequences', 'HDFS')
split_dataset('data/sequences/BGL_sequences.json', 'data/sequences', 'BGL')