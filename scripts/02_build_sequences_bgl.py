"""Construye secuencias usando ventana fija."""
import pandas as pd
import json
from tqdm import tqdm

WINDOW_SIZE = 100  # Hiperparámetro: tamaño de ventana

print("Cargando logs estructurados...")
df = pd.read_csv('data/parsed/BGL/BGL_log_structured.csv')

# La columna 'Label' contiene "-" para normal o un código de alerta para anomalía
df['IsAnomaly'] = (df['Label'] != '-').astype(int)

print(f"Total líneas: {len(df):,}")
print(f"Anomalías: {df['IsAnomaly'].sum():,}")

# Construir ventanas fijas
print(f"Construyendo ventanas de {WINDOW_SIZE} eventos...")
sequences = []
for i in tqdm(range(0, len(df) - WINDOW_SIZE + 1, WINDOW_SIZE)):
    window = df.iloc[i:i + WINDOW_SIZE]
    events = window['EventId'].tolist()
    # La ventana es anómala si contiene al menos una línea de alerta
    label = int(window['IsAnomaly'].sum() > 0)
    sequences.append({
        'WindowId': i // WINDOW_SIZE,
        'EventSequence': events,
        'Label': label
    })

print(f"Total ventanas: {len(sequences):,}")
print(f"Ventanas anómalas: {sum(s['Label'] for s in sequences):,}")
print(f"Ventanas normales: {sum(1 - s['Label'] for s in sequences):,}")

with open('data/sequences/BGL_sequences.json', 'w') as f:
    json.dump(sequences, f)

print("Secuencias BGL guardadas en data/sequences/BGL_sequences.json")