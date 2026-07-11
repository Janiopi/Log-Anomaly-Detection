"""Construye secuencias de eventos agrupadas por Block ID."""
import re
import pandas as pd
import json
from collections import OrderedDict
from tqdm import tqdm

# Cargar logs estructurados
print("Cargando logs estructurados...")
df = pd.read_csv('data/parsed/HDFS/HDFS_log_structured.csv')

# Cargar etiquetas
labels_df = pd.read_csv('data/raw/HDFS/preprocessed/anomaly_label.csv')
labels_dict = dict(zip(labels_df['BlockId'], labels_df['Label']))

# Extraer Block ID de cada línea
print("Extrayendo Block IDs...")
df['BlockId'] = df['Content'].str.extract(r'(blk_-?\d+)', expand=False)
df = df.dropna(subset=['BlockId'])

# Construir secuencias
print("Construyendo secuencias por Block ID...")
sequences = OrderedDict()
for _, row in tqdm(df.iterrows(), total=len(df)):
    bid = row['BlockId']
    if bid not in sequences:
        sequences[bid] = []
    sequences[bid].append(row['EventId'])

# Asignar etiquetas
print("Asignando etiquetas...")
data = []
for bid, events in sequences.items():
    label = 1 if labels_dict.get(bid, 'Normal') == 'Anomaly' else 0
    data.append({'BlockId': bid, 'EventSequence': events, 'Label': label})

# Guardar
print(f"Total secuencias: {len(data):,}")
print(f"Anomalías: {sum(d['Label'] for d in data):,}")
print(f"Normales: {sum(1 - d['Label'] for d in data):,}")

with open('data/sequences/HDFS_sequences.json', 'w') as f:
    json.dump(data, f)

print(" Secuencias HDFS guardadas en data/sequences/HDFS_sequences.json")