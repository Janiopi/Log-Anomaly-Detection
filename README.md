# Detección de Anomalías en Logs: Isolation Forest vs DeepLog vs LogBERT

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](./LICENSE)

Pipeline experimental completo para la evaluación comparativa de tres paradigmas de
detección de anomalías en logs de sistemas distribuidos: **Isolation Forest** (método
estadístico), **DeepLog** (LSTM) y **LogBERT** (Transformer).



---

## Resumen

Este pipeline implementa de extremo a extremo el preprocesamiento, entrenamiento y
evaluación de tres modelos de detección de anomalías en logs sobre los datasets
benchmark **HDFS** (11.2M líneas) y **BGL** (4.7M líneas) del repositorio
[LogHub](https://github.com/logpai/loghub). El parser **Drain** transforma los logs
crudos en plantillas estructuradas que alimentan a los tres modelos bajo condiciones
experimentales equivalentes (mismos datos, misma semilla, mismas métricas).

---

## Estructura del Repositorio

```
Log-Anomaly-Detection/
├── data/
│   ├── raw/                                  # Logs crudos descargados de LogHub/Zenodo
│   │   ├── HDFS/HDFS.log                     # 11,175,629 líneas
│   │   ├── HDFS/anomaly_label.csv            # Etiquetas por Block ID
│   │   └── BGL/BGL.log                       # 4,747,963 líneas
│   ├── parsed/                               # Salida de Drain: logs estructurados
│   │   ├── HDFS/HDFS_log_structured.csv     # EventId + EventTemplate por línea
│   │   └── BGL/BGL_log_structured.csv
│   └── sequences/                            # Secuencias agrupadas (JSON)
│       ├── HDFS_sequences.json               # Agrupación por Block ID
│       ├── BGL_sequences.json                # Ventana fija de 100 eventos
│       ├── *_train.json / *_test.json        # Split 80/20
│       └── common_quick_test/                # Subconjunto común para comparación
├── scripts/                                  # Scripts del pipeline (Etapas 1–5)
│   ├── verify_setup.py                       # Verificación de dependencias
│   ├── 01_parse_hdfs.py / 01_parse_bgl.py    # Parsing con Drain
│   ├── 02_build_sequences_*.py               # Construcción de secuencias
│   ├── 03_split_train_test.py                # División train/test
│   ├── 04a_train_isolation_forest_*.py       # Entrenamiento Isolation Forest
│   └── 05_*.py                               # Evaluación y subconjuntos comunes
├── notebooks/                                # Notebooks para Google Colab (GPU)
│   ├── 04b_deeplog.ipynb                     # Entrenamiento DeepLog (LSTM)
│   ├── 04c_logbert_hdfs.ipynb                # Entrenamiento LogBERT (HDFS)
│   └── 04c_logbert_bgl.ipynb                 # Entrenamiento LogBERT (BGL)
├── models/                                   # Artefactos entrenados (.pkl, .pt)
├── results/                                  # Métricas, predicciones, reportes
│   ├── experiments_index.jsonl               # Índice maestro de experimentos
│   └── common_subset/                        # Evaluación sobre subconjunto común
├── main.pdf                                  # PDF de la tesis (referencia)
├── Guia_Replicacion_Pipeline.md              # Guía detallada de replicación
├── requirements.txt                          # Dependencias Python
└── README.md
```

---

## Pipeline Experimental

```
┌──────────────┐    ┌──────────┐    ┌──────────────┐    ┌──────────────┐    ┌───────────────┐    ┌───────────┐
│   Datasets   │───▶│  Drain   │───▶│  Secuencias  │───▶│   División   │───▶│ Entrenamiento │───▶│ Métricas  │
│ (HDFS, BGL)  │    │ (Parser) │    │  (Block ID / │    │  Train/Test  │    │ IF/DL/LB      │    │ (F1, ms)  │
│              │    │          │    │   Ventana)   │    │   80/20       │    │               │    │           │
└──────────────┘    └──────────┘    └──────────────┘    └──────────────┘    └───────────────┘    └───────────┘
   Etapa 1            Etapa 2          Etapa 3              Etapa 4             Etapa 5            Etapa 6
```

| Etapa | Entrada | Salida | Herramienta | Entorno |
|-------|---------|--------|-------------|---------|
| 1. Obtención | URLs Zenodo | Archivos `.log` | wget, unzip | Local |
| 2. Parsing | Logs crudos | CSV estructurado | Drain (`logparser3`) | Local (CPU) |
| 3. Secuencias | CSV + etiquetas | JSON con secuencias | Python + pandas | Local (CPU) |
| 4. Train/Test | Secuencias | `_train.json` / `_test.json` | scikit-learn | Local (CPU) |
| 5a. IF | Train set | `model.pkl` + métricas | scikit-learn | Local (CPU) |
| 5b. DeepLog | Train set | `model.pt` + métricas | PyTorch | Colab (GPU L4) |
| 5c. LogBERT | Train set | `model.pt` + métricas | PyTorch + Transformers | Colab (GPU L4) |
| 6. Evaluación | Modelos + test | Tablas y gráficos | Python | Local / Colab |

### Decisiones de diseño (D1–D6)

1. **D1. Parser:** Drain con `depth=4`, `st=0.5`, `maxChild=100`.
2. **D2. Secuencias:** HDFS por Block ID; BGL por ventana fija de 100 eventos.
3. **D3. Split:** 80/20 estratificado, train solo con secuencias normales.
4. **D4. OOV:** Eventos no vistos en test mapeados a token `<UNK>`.
5. **D5. Representación:** IF usa TF-IDF; DeepLog usa secuencias de EventIds; LogBERT usa tokenización BERT.
6. **D6. Semilla:** `random_state=42` para reproducibilidad.

---

## Datasets

| Característica | HDFS | BGL |
|----------------|------|-----|
| **Sistema** | Hadoop Distributed File System | Blue Gene/L Supercomputer |
| **Líneas de log** | 11,175,629 | 4,747,963 |
| **Plantillas (Drain)** | 48 | 454 |
| **Anomalías** | 16,838 bloques (~2.9%) | 348,460 líneas (~7.3%) |
| **Agrupación** | Block ID (sesión natural) | Ventana fija de 100 eventos |
| **Período** | 38.7 horas | 214 días |
| **Fuente** | [LogHub / Zenodo](https://zenodo.org/records/8196385) | [LogHub / Zenodo](https://zenodo.org/records/8196385) |

---

## Modelos

### Isolation Forest — Línea Base Estadística
- **Paradigma:** Método no supervisado basado en árboles de aislamiento.
- **Representación:** TF-IDF (1000 dimensiones) sobre secuencias.
- **Implementación:** `sklearn.ensemble.IsolationForest`.
- **Entorno:** CPU local. Entrenamiento < 2 s.
- **Scripts:** `04a_train_isolation_forest_hdfs.py` / `_bgl.py`.

### DeepLog — Modelo Secuencial (LSTM)
- **Paradigma:** Predicción del siguiente evento de log con LSTM.
- **Arquitectura:** Embedding → 2× LSTM (64 unidades) → FC + Softmax.
- **Implementación:** PyTorch, basado en [Du et al. (2017)](https://doi.org/10.1145/3133956.3134015).
- **Entorno:** Google Colab con GPU NVIDIA L4 (24 GB VRAM). ~30 min de entrenamiento.
- **Notebook:** `04b_deeplog.ipynb`.

### LogBERT — Modelo de Atención (Transformer)
- **Paradigma:** Encoder Transformer con objetivos auto-supervisados (MLKP + VHM).
- **Arquitectura:** 4 capas Transformer, 4 cabezas, `d_model=256`.
- **Implementación:** PyTorch + Hugging Face Transformers, basado en [Guo et al. (2021)](https://arxiv.org/abs/2103.04475).
- **Entorno:** Google Colab con GPU NVIDIA L4. Configuración reducida (`QUICK_FULL_PIPELINE`, 5000 secuencias) por limitaciones de VRAM.
- **Notebooks:** `04c_logbert_hdfs.ipynb` / `04c_logbert_bgl.ipynb`.

---

## Métricas de Evaluación

Los tres modelos se evalúan sobre un **subconjunto común de prueba** para garantizar
comparabilidad directa. Las métricas de DeepLog y LogBERT se encuentran documentadas
en los JSON del repositorio de la tesis (`metrics/`).

### HDFS — Subconjunto común (1,651 secuencias: 1,000 normales + 651 anómalas)

| Modelo | Accuracy | Precision | Recall | F1-Score | FP | FN | Latencia (ms/seq) |
|--------|----------|-----------|--------|----------|----|----|---------------------|
| Isolation Forest | 75.71% | 90.85% | 42.70% | **58.10%** | 28 | 373 | 0.034 |
| DeepLog | 91.10% | 99.03% | 78.19% | **87.38%** | 5 | 142 | 0.830 |
| LogBERT | 77.65% | 98.96% | 43.78% | **60.70%** | 3 | 366 | 3.509 |

### BGL — Subconjunto común (2,000 secuencias: 1,000 normales + 1,000 anómalas)

| Modelo | Accuracy | Precision | Recall | F1-Score | FP | FN | Latencia (ms/seq) |
|--------|----------|-----------|--------|----------|----|----|---------------------|
| Isolation Forest | 49.35% | 48.73% | 25.00% | **33.05%** | 263 | 750 | 0.024 |
| DeepLog | 97.90% | 96.78% | 99.10% | **97.92%** | 33 | 9 | 0.791 |
| LogBERT | 97.55% | 97.79% | 97.30% | **97.54%** | 22 | 27 | 9.850 |

### Métricas sobre el conjunto completo (Isolation Forest y DeepLog)

| Modelo | Dataset | F1-Score | Precision | Recall | ROC-AUC |
|--------|---------|----------|-----------|--------|---------|
| Isolation Forest | HDFS | 0.6916 | 0.7656 | 0.6307 | 0.9581 |
| Isolation Forest | BGL | 0.3041 | 0.3646 | 0.2608 | 0.2900 |
| DeepLog | HDFS | 0.6680 | 0.9610 | 0.5119 | 0.7546 |
| DeepLog | BGL | 0.9676 | 0.9488 | 0.9871 | 0.9924 |

> **Nota:** LogBERT no fue evaluado sobre el conjunto completo por restricciones de
> tiempo de sesión y VRAM en Google Colab. Se utilizó `QUICK_FULL_PIPELINE` con 5,000
> secuencias de entrenamiento.

### Hallazgos principales

- **DeepLog** obtuvo el mejor F1-Score global en ambos datasets, con el mejor equilibrio
  entre sensibilidad (recall) y control de falsas alarmas (precision).
- **LogBERT** produjo consistentemente la menor cantidad de falsos positivos,
  pero su recall en HDFS fue limitado por el volumen reducido de entrenamiento.
- **Isolation Forest** es el más rápido por varios órdenes de magnitud (~0.03 ms/seq),
  pero su capacidad para modelar dependencias secuenciales es limitada. En BGL su
  rendimiento es bajo incluso tras optimizar el parámetro `contamination`.
- El costo computacional cuadrático de la atención en LogBERT ($O(n^2 \cdot d)$)
  impidió el entrenamiento sobre el dataset completo, confirmando empíricamente el
  compromiso entre capacidad de modelado y eficiencia.

---

## Requisitos

### Software

- **Python** 3.9+ (recomendado 3.10)
- **Google Colab** (Free o Pro) con GPU para DeepLog y LogBERT

```bash
# Clonar e instalar
git clone <url-del-repo>
cd Log-Anomaly-Detection
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Verificar instalación
python scripts/verify_setup.py
```

### Hardware

| Componente | Mínimo | Recomendado |
|------------|--------|-------------|
| CPU | x86_64 | x86_64 |
| RAM | 8 GB | 16 GB |
| Disco | 20 GB | 50 GB |
| GPU | Colab Free | Colab Pro (NVIDIA L4, 24 GB VRAM) |

---

## Replicación Rápida

La guía completa de replicación paso a paso está en [`Guia_Replicacion_Pipeline.md`](./Guia_Replicacion_Pipeline.md).
A continuación, un resumen de los comandos principales:

```bash
# 1. Descargar datasets (ver Guia_Replicacion_Pipeline.md)
# 2. Parsing con Drain
python scripts/01_parse_hdfs.py
python scripts/01_parse_bgl.py

# 3. Construir secuencias
python scripts/02_build_sequences_hdfs.py
python scripts/02_build_sequences_bgl.py

# 4. Dividir train/test
python scripts/03_split_train_test.py

# 5a. Entrenar y evaluar Isolation Forest (local)
python scripts/04a_train_isolation_forest_hdfs.py
python scripts/04a_train_isolation_forest_bgl.py

# 5b-c. DeepLog y LogBERT se entrenan en Google Colab
#        Subir notebooks/04b_deeplog.ipynb a Colab
#        Subir notebooks/04c_logbert_*.ipynb a Colab

# 6. Crear subconjunto común y comparar
python scripts/05_quick_test.py
python scripts/05_test_isolation_forest_quick.py
```

---

## Referencias Principales

| Referencia | Descripción |
|------------|-------------|
| [LogHub](https://github.com/logpai/loghub) | Colección de datasets de logs (Zhu et al., 2023) |
| [Drain](https://github.com/logpai/logparser) | Parser de logs en línea (He et al., 2017) |
| [Isolation Forest](https://doi.org/10.1109/ICDM.2008.17) | Detección de anomalías mediante árboles (Liu et al., 2008) |
| [DeepLog](https://doi.org/10.1145/3133956.3134015) | LSTM para detección en logs (Du et al., 2017) |
| [LogBERT](https://github.com/HelenGuohx/logbert) | Transformer auto-supervisado para logs (Guo et al., 2021) |
| [Transformer](https://arxiv.org/abs/1706.03762) | Atención para secuencias (Vaswani et al., 2017) |

---

## Licencia

Los datasets HDFS y
BGL son distribuidos por LogHub bajo sus propios términos. Las implementaciones de Drain,
DeepLog y LogBERT pertenecen a sus respectivos autores y se utilizan con fines académicos.

---

