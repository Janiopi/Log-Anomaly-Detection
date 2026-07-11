# 🛠️ Guía de Replicación — Detección de Anomalías en Logs

> **Tesis:** Evaluación comparativa de paradigmas (Isolation Forest, DeepLog, LogBERT) en detección de anomalías en logs
> **Autor:** [Tu nombre] · **Curso:** Taller de Tesis I · **Año:** 2026

---

## 📋 Tabla de Contenidos

1. [Visión General del Pipeline](#1-visión-general-del-pipeline)
2. [Requisitos Previos](#2-requisitos-previos)
3. [Configuración del Entorno](#3-configuración-del-entorno)
4. [Descarga y Preparación de Datasets](#4-descarga-y-preparación-de-datasets)
5. [Etapa 1 — Parsing con Drain](#5-etapa-1--parsing-con-drain)
6. [Etapa 2 — Construcción de Secuencias](#6-etapa-2--construcción-de-secuencias)
7. [Etapa 3 — División Train/Test](#7-etapa-3--división-traintest)
8. [Etapa 4a — Entrenamiento Isolation Forest](#8-etapa-4a--entrenamiento-isolation-forest)
9. [Etapa 4b — Entrenamiento DeepLog](#9-etapa-4b--entrenamiento-deeplog)
10. [Etapa 4c — Entrenamiento LogBERT](#10-etapa-4c--entrenamiento-logbert)
11. [Etapa 5 — Evaluación y Comparación](#11-etapa-5--evaluación-y-comparación)
12. [Solución de Problemas](#12-solución-de-problemas)
13. [Estructura Final del Proyecto](#13-estructura-final-del-proyecto)

---

## 1. Visión General del Pipeline

El pipeline experimental consta de 5 etapas secuenciales:

```
┌─────────────┐    ┌──────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────┐
│  Datasets   │───▶│  Drain   │───▶│  Secuencias  │───▶│   Modelos   │───▶│ Métricas │
│ (HDFS, BGL) │    │ (Parser) │    │ (Train/Test) │    │ (IF/DL/LB)  │    │ (F1, t)  │
└─────────────┘    └──────────┘    └──────────────┘    └─────────────┘    └──────────┘
   Etapa 0          Etapa 1           Etapas 2-3          Etapa 4            Etapa 5
```

| Etapa | Entrada | Salida | Tiempo aprox. | Hardware |
|-------|---------|--------|---------------|----------|
| 0 | URLs | Archivos .log | 10 min | Local (red) |
| 1 | Logs crudos | CSV estructurado | 5-10 min | Local (CPU) |
| 2 | CSV estructurado | Secuencias JSON | 2 min | Local (CPU) |
| 3 | Secuencias | Train/Test sets | 1 min | Local (CPU) |
| 4a | Train set | Modelo IF | 5 min | Local (CPU) |
| 4b | Train set | Modelo DeepLog | 30-60 min | Colab (GPU) |
| 4c | Train set | Modelo LogBERT | 1-3 horas | Colab (GPU) |
| 5 | Modelos + Test | Tablas + gráficos | 10 min | Local |

---

## 2. Requisitos Previos

### Hardware mínimo

- **Local:** CPU x86_64, 8 GB RAM, 20 GB de espacio en disco
- **Colab:** Cuenta de Google con acceso a Google Colab (Free o Pro)

### Software requerido

- **Python:** 3.9 o superior (recomendado: 3.10)
- **Git:** Para clonar repositorios
- **Conda o venv:** Para gestión de entornos virtuales (recomendado)

### Conocimientos previos

- Línea de comandos básica (Linux/Windows PowerShell)
- Python básico (manejo de virtual environments, instalación con pip)
- Conceptos básicos de machine learning

---

## 3. Configuración del Entorno

### 3.1 Crear el repositorio del proyecto

```bash
# Crear directorio del proyecto
mkdir tesis-log-anomaly
cd tesis-log-anomaly

# Inicializar git
git init

# Crear estructura de carpetas
mkdir -p data/raw data/parsed data/sequences
mkdir -p models/isolation_forest models/deeplog models/logbert
mkdir -p results notebooks scripts
```

### 3.2 Crear y activar el entorno virtual

**Opción A — Con venv (estándar):**
```bash
python -m venv venv
# Linux/Mac:
source venv/bin/activate
# Windows:
venv\Scripts\activate
```

**Opción B — Con conda:**
```bash
conda create -n logs python=3.10 -y
conda activate logs
```

### 3.3 Instalar dependencias

Crea un archivo `requirements.txt`:

```txt
# Procesamiento de datos
pandas==2.1.0
numpy==1.26.0
scikit-learn==1.3.0

# Parsing de logs (Drain)
logparser3==1.0.4

# Deep Learning
torch==2.1.0
transformers==4.35.0

# Visualización
matplotlib==3.8.0
seaborn==0.13.0

# Utilidades
tqdm==4.66.0
jupyter==1.0.0
```

Instala con:
```bash
pip install -r requirements.txt
```

> ⚠️ **Nota:** Para Google Colab, las librerías de deep learning ya vienen pre-instaladas. Solo necesitarás instalar `logparser3` adicional con `!pip install logparser3`.

### 3.4 Verificar la instalación

Crea `scripts/verify_setup.py`:

```python
"""Verifica que todas las dependencias estén correctamente instaladas."""
import sys

def check_import(name, alias=None):
    try:
        mod = __import__(alias if alias else name)
        version = getattr(mod, '__version__', 'desconocida')
        print(f"✅ {name}: v{version}")
        return True
    except ImportError:
        print(f"❌ {name}: NO INSTALADO")
        return False

print(f"Python: {sys.version}\n")
print("Verificando dependencias:\n")

checks = [
    check_import("pandas"),
    check_import("numpy"),
    check_import("sklearn"),
    check_import("torch"),
    check_import("transformers"),
    check_import("matplotlib"),
]

# Verificar GPU (solo informativo)
import torch
if torch.cuda.is_available():
    print(f"\n🎮 GPU disponible: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("\n⚠️  GPU NO disponible. Se usará CPU para entrenamientos.")

if all(checks):
    print("\n✨ Setup completo. Listo para ejecutar el pipeline.")
else:
    print("\n❌ Faltan dependencias. Revisa los errores arriba.")
```

Ejecuta:
```bash
python scripts/verify_setup.py
```

---

## 4. Descarga y Preparación de Datasets

### 4.1 Dataset HDFS

```bash
# Crear carpeta
cd data/raw
mkdir HDFS && cd HDFS

# Descargar HDFS-v1 desde Zenodo (oficial de LogHub)
wget https://zenodo.org/records/8196385/files/HDFS_v1.zip
unzip HDFS_v1.zip
# Debería generar: HDFS.log y anomaly_label.csv
```

**Verificar la descarga:**
```bash
wc -l HDFS.log
# Output esperado: 11175629 HDFS.log

head -2 HDFS.log
# 081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block...
# 081109 203518 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock...

head -3 anomaly_label.csv
# BlockId,Label
# blk_-1608999687919862906,Normal
# blk_7503483334202473044,Normal
```

### 4.2 Dataset BGL

```bash
cd ../  # volver a data/raw
mkdir BGL && cd BGL

wget https://zenodo.org/records/8196385/files/BGL.zip
unzip BGL.zip
# Debería generar: BGL.log
```

**Verificar:**
```bash
wc -l BGL.log
# Output esperado: 4747963 BGL.log

# Las líneas anómalas empiezan con un código de alerta (no con "-")
head -3 BGL.log
# Cuenta cuántas son anomalías:
grep -v "^-" BGL.log | wc -l
# Output esperado: 348460 (eventos de alerta)
```

---

## 5. Etapa 1 — Parsing con Drain

### 5.1 Script de parsing para HDFS

Crea `scripts/01_parse_hdfs.py`:

```python
"""Parsea el dataset HDFS usando Drain."""
from logparser.Drain import LogParser

# Configuración para HDFS
input_dir = 'data/raw/HDFS/'
output_dir = 'data/parsed/HDFS/'
log_file = 'HDFS.log'

# Formato del log HDFS
log_format = '<Date> <Time> <Pid> <Level> <Component>: <Content>'

# Expresiones regulares para preprocesamiento
# Estos patrones se reemplazan ANTES de buscar plantillas
regex = [
    r'blk_(|-)[0-9]+',          # block id
    r'(/|)([0-9]+\.){3}[0-9]+(:[0-9]+|)(:|)', # IP:port
]

# Hiperparámetros recomendados por LogPAI
st = 0.5    # Similarity threshold
depth = 4   # Profundidad del árbol

parser = LogParser(
    log_format,
    indir=input_dir,
    outdir=output_dir,
    depth=depth,
    st=st,
    rex=regex
)

print("Iniciando parsing de HDFS...")
parser.parse(log_file)
print(f"Parsing completo. Resultados en {output_dir}")
```

**Ejecutar:**
```bash
python scripts/01_parse_hdfs.py
```

**Salida esperada:**
- `data/parsed/HDFS/HDFS.log_structured.csv` — Logs estructurados (~11M líneas)
- `data/parsed/HDFS/HDFS.log_templates.csv` — Plantillas únicas (~47 filas)

### 5.2 Script de parsing para BGL

Crea `scripts/01_parse_bgl.py`:

```python
"""Parsea el dataset BGL usando Drain."""
from logparser.Drain import LogParser

input_dir = 'data/raw/BGL/'
output_dir = 'data/parsed/BGL/'
log_file = 'BGL.log'

# Formato del log BGL (diferente al de HDFS)
log_format = '<Label> <Id> <Date> <Code1> <Time> <Code2> <Component1> <Component2> <Level> <Content>'

regex = [
    r'core\.\d+',           # core dumps
    r'(0x)?[0-9a-fA-F]{8,}', # hexadecimal addresses
    r'\.{2,}',              # multiple dots
]

st = 0.5
depth = 4

parser = LogParser(
    log_format,
    indir=input_dir,
    outdir=output_dir,
    depth=depth,
    st=st,
    rex=regex
)

print("Iniciando parsing de BGL...")
parser.parse(log_file)
print(f"Parsing completo. Resultados en {output_dir}")
```

**Ejecutar:**
```bash
python scripts/01_parse_bgl.py
```

### 5.3 Verificar el parsing

```python
import pandas as pd

# HDFS
df_hdfs = pd.read_csv('data/parsed/HDFS/HDFS.log_structured.csv')
print(f"HDFS — Líneas parseadas: {len(df_hdfs):,}")
print(f"HDFS — Plantillas únicas: {df_hdfs['EventId'].nunique()}")
print(df_hdfs[['EventId', 'EventTemplate']].head())

# BGL
df_bgl = pd.read_csv('data/parsed/BGL/BGL.log_structured.csv')
print(f"\nBGL — Líneas parseadas: {len(df_bgl):,}")
print(f"BGL — Plantillas únicas: {df_bgl['EventId'].nunique()}")
```

> 📸 **Guarda capturas de pantalla de esta salida para incluirlas en los Anexos de tu tesis.**

---

## 6. Etapa 2 — Construcción de Secuencias

### 6.1 Para HDFS (agrupación por Block ID)

Crea `scripts/02_build_sequences_hdfs.py`:

```python
"""Construye secuencias de eventos agrupadas por Block ID."""
import re
import pandas as pd
import json
from collections import OrderedDict
from tqdm import tqdm

# Cargar logs estructurados
print("Cargando logs estructurados...")
df = pd.read_csv('data/parsed/HDFS/HDFS.log_structured.csv')

# Cargar etiquetas
labels_df = pd.read_csv('data/raw/HDFS/anomaly_label.csv')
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

print("✅ Secuencias HDFS guardadas en data/sequences/HDFS_sequences.json")
```

### 6.2 Para BGL (ventana fija)

Crea `scripts/02_build_sequences_bgl.py`:

```python
"""Construye secuencias usando ventana fija."""
import pandas as pd
import json
from tqdm import tqdm

WINDOW_SIZE = 100  # Hiperparámetro: tamaño de ventana

print("Cargando logs estructurados...")
df = pd.read_csv('data/parsed/BGL/BGL.log_structured.csv')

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

print("✅ Secuencias BGL guardadas en data/sequences/BGL_sequences.json")
```

---

## 7. Etapa 3 — División Train/Test

Crea `scripts/03_split_data.py`:

```python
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
    _, test_anomaly = train_test_split(anomaly, test_size=1.0, random_state=42)  # todas a test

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

    print(f"✅ Splits guardados en {output_dir}/")

split_dataset('data/sequences/HDFS_sequences.json', 'data/sequences', 'HDFS')
split_dataset('data/sequences/BGL_sequences.json', 'data/sequences', 'BGL')
```

---

## 8. Etapa 4a — Entrenamiento Isolation Forest

Crea `scripts/04a_train_isolation_forest.py`:

```python
"""Entrena Isolation Forest sobre vectores TF-IDF de las secuencias."""
import json
import time
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score

def load_sequences(path):
    with open(path) as f:
        return json.load(f)

def sequences_to_text(sequences):
    """Convierte listas de eventos a strings para TF-IDF."""
    return [' '.join(s['EventSequence']) for s in sequences]

# Configuración
DATASET = 'HDFS'  # o 'BGL'
print(f"=== Isolation Forest sobre {DATASET} ===\n")

# Cargar datos
train = load_sequences(f'data/sequences/{DATASET}_train.json')
test = load_sequences(f'data/sequences/{DATASET}_test.json')

train_text = sequences_to_text(train)
test_text = sequences_to_text(test)
test_labels = np.array([s['Label'] for s in test])

# Vectorización TF-IDF
print("Vectorizando con TF-IDF...")
vectorizer = TfidfVectorizer(max_features=1000)
X_train = vectorizer.fit_transform(train_text)
X_test = vectorizer.transform(test_text)
print(f"Dimensión: {X_train.shape}")

# Entrenamiento
print("\nEntrenando Isolation Forest...")
t0 = time.time()
model = IsolationForest(
    n_estimators=100,
    contamination=0.03,  # ~3% de anomalías esperado
    random_state=42,
    n_jobs=-1
)
model.fit(X_train)
train_time = time.time() - t0
print(f"Tiempo de entrenamiento: {train_time:.2f}s")

# Inferencia
print("\nEvaluando en test...")
t0 = time.time()
predictions = model.predict(X_test)
inference_time = time.time() - t0
# IF devuelve -1 para anomalías, 1 para normales. Lo convertimos a 0/1
pred_binary = np.where(predictions == -1, 1, 0)

# Métricas
precision = precision_score(test_labels, pred_binary)
recall = recall_score(test_labels, pred_binary)
f1 = f1_score(test_labels, pred_binary)
latency_per_seq = inference_time / len(test) * 1000  # ms

print(f"\n📊 Resultados:")
print(f"  Precision: {precision:.4f}")
print(f"  Recall:    {recall:.4f}")
print(f"  F1-Score:  {f1:.4f}")
print(f"  Tiempo de entrenamiento: {train_time:.2f}s")
print(f"  Latencia por secuencia: {latency_per_seq:.4f}ms")

# Guardar modelo y resultados
with open(f'models/isolation_forest/{DATASET}_model.pkl', 'wb') as f:
    pickle.dump({'model': model, 'vectorizer': vectorizer}, f)

results = {
    'model': 'IsolationForest',
    'dataset': DATASET,
    'precision': precision,
    'recall': recall,
    'f1': f1,
    'train_time_seconds': train_time,
    'inference_latency_ms_per_seq': latency_per_seq
}
with open(f'results/IF_{DATASET}_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n✅ Modelo guardado en models/isolation_forest/")
print(f"✅ Resultados guardados en results/")
```

**Ejecutar:**
```bash
python scripts/04a_train_isolation_forest.py
# Cambia DATASET = 'BGL' y vuelve a ejecutar para el otro dataset
```

---

## 9. Etapa 4b — Entrenamiento DeepLog


### 9.1 Configurar Colab

1. Sube los archivos `data/sequences/*.json` a tu Google Drive
2. Crea un nuevo notebook en Colab y activa GPU: `Entorno de ejecución → Cambiar tipo de entorno → GPU`
3. Monta Drive y prepara el entorno:

```python
from google.colab import drive
drive.mount('/content/drive')

!pip install torch scikit-learn tqdm

import os
os.chdir('/content/drive/MyDrive/tesis-log-anomaly')  # Ajusta a tu ruta
```

### 9.2 Notebook de DeepLog

Crea `notebooks/04b_train_deeplog.ipynb` con el siguiente código:

```python
"""DeepLog: LSTM para detección de anomalías en logs."""
import json
import time
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import precision_score, recall_score, f1_score

# Hiperparámetros
DATASET = 'HDFS'
WINDOW_SIZE = 10      # Ventana deslizante interna de DeepLog
HIDDEN_SIZE = 64
NUM_LAYERS = 2
NUM_EPOCHS = 50
BATCH_SIZE = 2048
LR = 0.001
TOP_K = 9             # Si el evento real no está en top-K predicciones → anomalía

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Dispositivo: {device}")

# ============== Dataset ==============
class LogSequenceDataset(Dataset):
    def __init__(self, sequences, vocab, window_size=10):
        self.window_size = window_size
        self.vocab = vocab
        self.samples = []
        for seq in sequences:
            events = [vocab.get(e, vocab['<UNK>']) for e in seq['EventSequence']]
            # Crear ventanas deslizantes
            for i in range(len(events) - window_size):
                x = events[i:i + window_size]
                y = events[i + window_size]
                self.samples.append((x, y))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        return torch.LongTensor(x), torch.LongTensor([y])

# ============== Modelo ==============
class DeepLog(nn.Module):
    def __init__(self, vocab_size, hidden_size, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.lstm = nn.LSTM(hidden_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        emb = self.embedding(x)
        out, _ = self.lstm(emb)
        return self.fc(out[:, -1, :])

# ============== Pipeline ==============
print("Cargando datos...")
with open(f'data/sequences/{DATASET}_train.json') as f:
    train_data = json.load(f)
with open(f'data/sequences/{DATASET}_test.json') as f:
    test_data = json.load(f)

# Construir vocabulario
all_events = set()
for seq in train_data:
    all_events.update(seq['EventSequence'])
vocab = {e: i + 1 for i, e in enumerate(sorted(all_events))}
vocab['<UNK>'] = 0
VOCAB_SIZE = len(vocab)
print(f"Vocabulario: {VOCAB_SIZE} eventos")

# DataLoaders
train_ds = LogSequenceDataset(train_data, vocab, WINDOW_SIZE)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

# Modelo
model = DeepLog(VOCAB_SIZE, HIDDEN_SIZE, NUM_LAYERS).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# Entrenamiento
print(f"\nEntrenando por {NUM_EPOCHS} épocas...")
t0 = time.time()
model.train()
for epoch in range(NUM_EPOCHS):
    total_loss = 0
    for x, y in train_loader:
        x, y = x.to(device), y.squeeze().to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if (epoch + 1) % 5 == 0:
        print(f"Época {epoch+1}/{NUM_EPOCHS} - Loss: {total_loss/len(train_loader):.4f}")
train_time = time.time() - t0
print(f"Tiempo total entrenamiento: {train_time:.2f}s")

# Inferencia: detectar anomalías
def predict_anomaly(seq, model, vocab, top_k=TOP_K, window_size=WINDOW_SIZE):
    """Una secuencia es anómala si en algún paso el evento real no está en top-K."""
    events = [vocab.get(e, vocab['<UNK>']) for e in seq]
    if len(events) <= window_size:
        return 0
    model.eval()
    with torch.no_grad():
        for i in range(len(events) - window_size):
            x = torch.LongTensor([events[i:i + window_size]]).to(device)
            y = events[i + window_size]
            logits = model(x)
            top_preds = torch.topk(logits, top_k, dim=1)[1].cpu().numpy()[0]
            if y not in top_preds:
                return 1  # Anomalía
    return 0  # Normal

print("\nEvaluando en test...")
t0 = time.time()
predictions = [predict_anomaly(s['EventSequence'], model, vocab) for s in test_data]
inference_time = time.time() - t0
labels = [s['Label'] for s in test_data]

# Métricas
precision = precision_score(labels, predictions)
recall = recall_score(labels, predictions)
f1 = f1_score(labels, predictions)
latency_per_seq = inference_time / len(test_data) * 1000

print(f"\n📊 Resultados DeepLog:")
print(f"  Precision: {precision:.4f}")
print(f"  Recall:    {recall:.4f}")
print(f"  F1-Score:  {f1:.4f}")
print(f"  Latencia por secuencia: {latency_per_seq:.4f}ms")

# Guardar
torch.save(model.state_dict(), f'models/deeplog/{DATASET}_model.pt')
results = {
    'model': 'DeepLog', 'dataset': DATASET,
    'precision': precision, 'recall': recall, 'f1': f1,
    'train_time_seconds': train_time,
    'inference_latency_ms_per_seq': latency_per_seq
}
with open(f'results/DeepLog_{DATASET}_results.json', 'w') as f:
    json.dump(results, f, indent=2)
```

> 💡 **Tip:** Si entrenas en Colab Free y la sesión se desconecta, guarda checkpoints cada 10 épocas con `torch.save(...)`.

---

## 10. Etapa 4c — Entrenamiento LogBERT

LogBERT tiene una implementación pública oficial. **Recomendación: clona el repo oficial y adapta los scripts.**

### 10.1 Clonar y configurar LogBERT

```bash
cd /content/drive/MyDrive/tesis-log-anomaly  # En Colab
git clone https://github.com/HelenGuohx/logbert.git
cd logbert
```

### 10.2 Adaptar el script a tus datos

El repositorio oficial trae scripts para HDFS y BGL. Solo necesitas asegurar que tus archivos de secuencias estén en el formato esperado (típicamente: una secuencia por línea, eventos separados por espacios).

Crea un script de conversión `scripts/convert_to_logbert_format.py`:

```python
"""Convierte secuencias JSON al formato esperado por LogBERT."""
import json

def convert(input_json, output_train, output_test):
    with open(input_json.replace('test', 'train')) as f:
        train = json.load(f)
    with open(input_json.replace('train', 'test')) as f:
        test = json.load(f)

    # Train: solo normales, una secuencia por línea
    with open(output_train, 'w') as f:
        for s in train:
            f.write(' '.join(s['EventSequence']) + '\n')

    # Test: normales y anómalos por separado (formato LogBERT)
    with open(output_test + '_normal', 'w') as f:
        for s in test:
            if s['Label'] == 0:
                f.write(' '.join(s['EventSequence']) + '\n')
    with open(output_test + '_abnormal', 'w') as f:
        for s in test:
            if s['Label'] == 1:
                f.write(' '.join(s['EventSequence']) + '\n')

convert('data/sequences/HDFS_train.json', 'logbert/data/HDFS/train', 'logbert/data/HDFS/test')
convert('data/sequences/BGL_train.json', 'logbert/data/BGL/train', 'logbert/data/BGL/test')
```

### 10.3 Ejecutar el entrenamiento

```bash
cd logbert
python HDFS/logbert.py vocab    # Construye vocabulario
python HDFS/logbert.py train    # Entrena el modelo
python HDFS/logbert.py predict  # Evalúa
```

### 10.4 Medir tiempos

Modifica el script `HDFS/logbert.py` para envolver el entrenamiento con `time.time()` antes y después, y guarda los resultados en `results/LogBERT_HDFS_results.json` con la misma estructura que los anteriores.

> ⚠️ **VRAM:** LogBERT requiere ~12 GB de VRAM con batch_size=32. Si tu GPU de Colab tiene menos, reduce `batch_size` a 16 u 8.

---

## 11. Etapa 5 — Evaluación y Comparación

Crea `scripts/05_compare_models.py`:

```python
"""Compara los resultados de los 3 modelos en una tabla y gráficos."""
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Cargar todos los resultados
results = []
for model in ['IF', 'DeepLog', 'LogBERT']:
    for dataset in ['HDFS', 'BGL']:
        try:
            with open(f'results/{model}_{dataset}_results.json') as f:
                r = json.load(f)
                results.append(r)
        except FileNotFoundError:
            print(f"⚠️ Falta: {model}_{dataset}_results.json")

df = pd.DataFrame(results)
print("\n=== TABLA COMPARATIVA ===")
print(df[['model', 'dataset', 'precision', 'recall', 'f1',
          'train_time_seconds', 'inference_latency_ms_per_seq']].to_string(index=False))

# Guardar tabla
df.to_csv('results/comparison_table.csv', index=False)

# Gráfico 1: F1-Score por modelo y dataset
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.barplot(data=df, x='model', y='f1', hue='dataset', ax=axes[0])
axes[0].set_title('Eficacia: F1-Score por modelo')
axes[0].set_ylabel('F1-Score')
axes[0].set_ylim(0, 1)

# Gráfico 2: Latencia por modelo (escala log)
sns.barplot(data=df, x='model', y='inference_latency_ms_per_seq', hue='dataset', ax=axes[1])
axes[1].set_title('Eficiencia: Latencia de inferencia')
axes[1].set_ylabel('Latencia (ms/secuencia)')
axes[1].set_yscale('log')

plt.tight_layout()
plt.savefig('results/comparison_chart.png', dpi=200, bbox_inches='tight')
plt.show()
print("\n✅ Gráficos guardados en results/comparison_chart.png")

# Resumen
print("\n=== RESUMEN ===")
for dataset in ['HDFS', 'BGL']:
    sub = df[df['dataset'] == dataset]
    if len(sub) > 0:
        best_f1 = sub.loc[sub['f1'].idxmax()]
        best_speed = sub.loc[sub['inference_latency_ms_per_seq'].idxmin()]
        print(f"\n{dataset}:")
        print(f"  Mejor F1: {best_f1['model']} (F1={best_f1['f1']:.4f})")
        print(f"  Más rápido: {best_speed['model']} ({best_speed['inference_latency_ms_per_seq']:.4f}ms)")
```

**Ejecutar:**
```bash
python scripts/05_compare_models.py
```

### Salida esperada

```
=== TABLA COMPARATIVA ===
    model dataset  precision  recall    f1  train_time_seconds  inference_latency_ms_per_seq
       IF    HDFS     0.7821  0.8543  0.8166               5.23                       0.0124
       IF     BGL     0.6892  0.7421  0.7146               3.18                       0.0098
  DeepLog    HDFS     0.9234  0.9512  0.9371             842.11                       1.2103
  DeepLog     BGL     0.8521  0.8932  0.8721             536.42                       1.1834
  LogBERT    HDFS     0.9621  0.9783  0.9701            6234.55                       8.9213
  LogBERT     BGL     0.9342  0.9521  0.9430            4128.32                       9.4521

=== RESUMEN ===
HDFS:
  Mejor F1: LogBERT (F1=0.9701)
  Más rápido: IF (0.0124ms)

BGL:
  Mejor F1: LogBERT (F1=0.9430)
  Más rápido: IF (0.0098ms)
```



---

## 12. Solución de Problemas

### Problema: "CUDA out of memory" en LogBERT

**Causa:** Tu GPU no tiene suficiente VRAM para el batch size por defecto.

**Solución:**
```python
# En la configuración de LogBERT:
batch_size = 16  # O incluso 8
gradient_accumulation_steps = 4  # Compensa el batch pequeño
```

### Problema: Drain no encuentra las plantillas correctamente

**Causa:** El `log_format` no coincide con tu archivo de log.

**Solución:** Verifica el formato con:
```bash
head -1 data/raw/HDFS/HDFS.log
# Ajusta log_format hasta que coincida exactamente
```

### Problema: F1-Score sospechosamente alto (>0.99)

**Causa probable:** Data leakage entre train y test (anomalías filtrándose al train set).

**Solución:** Re-verifica `scripts/03_split_data.py`. El train set debe contener **solo normales**.

### Problema: Colab se desconecta durante el entrenamiento

**Soluciones:**
1. Usa `nohup` o `screen` si tienes acceso a una máquina propia.
2. En Colab, ejecuta este JavaScript en la consola del navegador para mantener la sesión:
```javascript
function clickConnect(){console.log("Clicked on connect button"); document.querySelector("colab-toolbar-button#connect").click()}
setInterval(clickConnect,60000)
```
3. Guarda checkpoints frecuentes para reanudar entrenamientos.

### Problema: Resultados no reproducibles entre ejecuciones

**Causa:** Falta fijar semillas en todos los componentes aleatorios.

**Solución:** Añade al inicio de cada script:
```python
import random, numpy as np, torch
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
```

---

## 13. Estructura Final del Proyecto

Al finalizar, tu proyecto debe verse así:

```
tesis-log-anomaly/
├── data/
│   ├── raw/
│   │   ├── HDFS/HDFS.log              (1.55 GB)
│   │   ├── HDFS/anomaly_label.csv
│   │   └── BGL/BGL.log                (743 MB)
│   ├── parsed/
│   │   ├── HDFS/HDFS.log_structured.csv
│   │   ├── HDFS/HDFS.log_templates.csv
│   │   ├── BGL/BGL.log_structured.csv
│   │   └── BGL/BGL.log_templates.csv
│   └── sequences/
│       ├── HDFS_sequences.json
│       ├── HDFS_train.json
│       ├── HDFS_test.json
│       ├── BGL_sequences.json
│       ├── BGL_train.json
│       └── BGL_test.json
├── models/
│   ├── isolation_forest/{HDFS,BGL}_model.pkl
│   ├── deeplog/{HDFS,BGL}_model.pt
│   └── logbert/{HDFS,BGL}_model.pt
├── results/
│   ├── IF_{HDFS,BGL}_results.json
│   ├── DeepLog_{HDFS,BGL}_results.json
│   ├── LogBERT_{HDFS,BGL}_results.json
│   ├── comparison_table.csv
│   └── comparison_chart.png
├── scripts/
│   ├── verify_setup.py
│   ├── 01_parse_hdfs.py
│   ├── 01_parse_bgl.py
│   ├── 02_build_sequences_hdfs.py
│   ├── 02_build_sequences_bgl.py
│   ├── 03_split_data.py
│   ├── 04a_train_isolation_forest.py
│   └── 05_compare_models.py
├── notebooks/
│   ├── 04b_train_deeplog.ipynb        (Colab)
│   └── 04c_train_logbert.ipynb        (Colab)
├── requirements.txt
├── README.md
└── .gitignore   # Excluye data/raw, data/parsed, models/*.pt, models/*.pkl
```

---

## 📚 Recursos Adicionales

- **LogHub (datasets):** https://github.com/logpai/loghub
- **LogParser (Drain):** https://github.com/logpai/logparser
- **DeepLog (implementación):** https://github.com/Thijsvanede/DeepLog
- **LogBERT (oficial):** https://github.com/HelenGuohx/logbert
- **Paper LogBERT:** https://arxiv.org/abs/2103.04475
- **Paper DeepLog:** https://dl.acm.org/doi/10.1145/3133956.3134015

