"""Entrena Isolation Forest sobre HDFS con vectores TF-IDF.

Versión v2 mínima:
- evita sobrescribir resultados por defecto;
- guarda cada corrida en carpetas únicas con RUN_ID;
- guarda modelo, métricas, configuración, predicciones, reporte e índice histórico.
"""
import csv
import hashlib
import json
import pickle
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# ── Hiperparámetros ──────────────────────────────────────────────────────────
CONFIG = {
    'dataset': 'HDFS',
    'run_name': '',  # deja vacío para timestamp automático
    'tfidf_max_features': 1000,
    'n_estimators': 100,
    'contamination': 0.03,
    'random_state': 42,
    'n_jobs': -1,

    # Por defecto NO se sobrescriben archivos estándar/latest.
    # Actívalo solo si quieres actualizar el archivo usado por el comparador.
    'update_standard_results': False,
}
# ──────────────────────────────────────────────────────────────────────────────

DATASET = CONFIG['dataset']
MODEL_NAME = 'IsolationForest'
MODEL_SLUG = 'isolation_forest'


def load_sequences(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def sequences_to_text(sequences):
    return [' '.join(map(str, s['EventSequence'])) for s in sequences]


def make_run_id():
    run_name = CONFIG.get('run_name', '').strip()
    if run_name:
        return run_name
    return datetime.now().strftime('%Y%m%d_%H%M%S_%f')


def ensure_dir(path):
    path.mkdir(parents=True, exist_ok=True)
    return path


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def append_jsonl(path, obj):
    ensure_dir(path.parent)
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(obj, ensure_ascii=False) + '\n')


def build_manifest(paths):
    manifest = []
    for path in paths:
        path = Path(path)
        if path.exists() and path.is_file():
            manifest.append({
                'path': str(path),
                'size_bytes': path.stat().st_size,
                'sha256': sha256_file(path),
            })
    return manifest


def main():
    run_id = make_run_id()
    dataset_slug = DATASET.lower()

    result_dir = ensure_dir(Path('results') / dataset_slug / MODEL_SLUG / run_id)
    model_dir = ensure_dir(Path('models') / dataset_slug / MODEL_SLUG / run_id)

    print(f"\n{'='*70}")
    print(f"=== Isolation Forest sobre {DATASET} ===")
    print(f"=== Run ID: {run_id} ===")
    print(f"=== Resultados: {result_dir} ===")
    print(f"=== Modelos: {model_dir} ===")
    print('='*70)
    print(f"Hiperparámetros: n_estimators={CONFIG['n_estimators']}, "
          f"contamination={CONFIG['contamination']}, "
          f"max_features={CONFIG['tfidf_max_features']}")

    config_path = result_dir / 'config.json'
    config_to_save = dict(CONFIG)
    config_to_save.update({
        'model': MODEL_NAME,
        'run_id': run_id,
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'result_dir': str(result_dir),
        'model_dir': str(model_dir),
    })
    write_json(config_path, config_to_save)

    train_path = Path(f'data/sequences/{DATASET}_train.json')
    test_path = Path(f'data/sequences/{DATASET}_test.json')
    if not train_path.exists():
        raise FileNotFoundError(f'No se encontró el archivo de entrenamiento: {train_path.resolve()}')
    if not test_path.exists():
        raise FileNotFoundError(f'No se encontró el archivo de prueba: {test_path.resolve()}')

    train = load_sequences(train_path)
    test = load_sequences(test_path)

    train_text = sequences_to_text(train)
    test_text = sequences_to_text(test)
    test_labels = np.array([int(s['Label']) for s in test])

    n_anomalies = int(test_labels.sum())
    print(f"Train samples: {len(train):,} | Test samples: {len(test):,} "
          f"({n_anomalies:,} anomalies)")

    print("\nVectorizando con TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=CONFIG['tfidf_max_features'])
    X_train = vectorizer.fit_transform(train_text)
    X_test = vectorizer.transform(test_text)
    print(f"Dimensión TF-IDF: {X_train.shape}")

    print("\nEntrenando Isolation Forest...")
    t0 = time.time()
    model = IsolationForest(
        n_estimators=CONFIG['n_estimators'],
        contamination=CONFIG['contamination'],
        random_state=CONFIG['random_state'],
        n_jobs=CONFIG['n_jobs'],
    )
    model.fit(X_train)
    train_time = time.time() - t0
    print(f"Tiempo de entrenamiento: {train_time:.2f}s")

    print("\nEvaluando en test...")
    t0 = time.time()
    raw_predictions = model.predict(X_test)
    scores = -model.decision_function(X_test)  # mayor score => más anómalo
    inference_time = time.time() - t0

    pred_binary = np.where(raw_predictions == -1, 1, 0)

    precision = float(precision_score(test_labels, pred_binary, zero_division=0))
    recall = float(recall_score(test_labels, pred_binary, zero_division=0))
    f1 = float(f1_score(test_labels, pred_binary, zero_division=0))
    accuracy = float(accuracy_score(test_labels, pred_binary))
    tn, fp, fn, tp = confusion_matrix(test_labels, pred_binary).ravel()
    latency_per_seq = float(inference_time / max(len(test), 1) * 1000)

    real_anomalies = int(test_labels.sum())
    predicted_anomalies = int(pred_binary.sum())

    try:
        roc_auc = float(roc_auc_score(test_labels, scores))
        pr_auc = float(average_precision_score(test_labels, scores))
    except ValueError:
        roc_auc = None
        pr_auc = None

    report = classification_report(
        test_labels,
        pred_binary,
        target_names=['normal', 'anomaly'],
        digits=4,
        zero_division=0,
    )

    print("\nResultados:")
    print(f"  Accuracy:   {accuracy:.4f}")
    print(f"  Precision:  {precision:.4f}")
    print(f"  Recall:     {recall:.4f}")
    print(f"  F1-Score:   {f1:.4f}")
    print(f"  ROC-AUC:    {roc_auc}")
    print(f"  PR-AUC:     {pr_auc}")
    print(f"  Matriz de confusión: TP={tp}  FP={fp}  TN={tn}  FN={fn}")
    print(f"  Anomalías reales:    {real_anomalies:,}")
    print(f"  Anomalías predichas: {predicted_anomalies:,}")
    print(f"  Tiempo de entrenamiento: {train_time:.2f}s")
    print(f"  Tiempo de inferencia:    {inference_time:.2f}s")
    print(f"  Latencia por secuencia:  {latency_per_seq:.4f}ms")

    model_artifact = {
        'model': model,
        'vectorizer': vectorizer,
        'config': CONFIG,
        'run_id': run_id,
    }

    model_path = model_dir / 'model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model_artifact, f)

    predictions_path = result_dir / 'predictions.csv'
    with open(predictions_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['sequence_id', 'true_label', 'pred_label', 'raw_prediction', 'anomaly_score'])
        for i, (true_label, pred_label, raw_pred, score) in enumerate(
            zip(test_labels, pred_binary, raw_predictions, scores)
        ):
            writer.writerow([i, int(true_label), int(pred_label), int(raw_pred), float(score)])

    report_path = result_dir / 'classification_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)

    metrics = {
        'model': MODEL_NAME,
        'dataset': DATASET,
        'run_id': run_id,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'accuracy': accuracy,
        'confusion_matrix': [[int(tn), int(fp)], [int(fn), int(tp)]],
        'tp': int(tp),
        'fp': int(fp),
        'tn': int(tn),
        'fn': int(fn),
        'real_anomalies': real_anomalies,
        'predicted_anomalies': predicted_anomalies,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'train_samples': len(train),
        'test_samples': len(test),
        'train_time_seconds': float(train_time),
        'inference_time_seconds': float(inference_time),
        'inference_latency_ms_per_seq': latency_per_seq,
        'tfidf_shape_train': list(X_train.shape),
        'tfidf_shape_test': list(X_test.shape),
        'hyperparameters': {
            'n_estimators': CONFIG['n_estimators'],
            'contamination': CONFIG['contamination'],
            'max_features': CONFIG['tfidf_max_features'],
            'random_state': CONFIG['random_state'],
            'n_jobs': CONFIG['n_jobs'],
        },
    }

    metrics_path = result_dir / 'metrics.json'
    write_json(metrics_path, metrics)

    timings_path = result_dir / 'timings.json'
    write_json(timings_path, {
        'train_time_seconds': float(train_time),
        'inference_time_seconds': float(inference_time),
        'inference_latency_ms_per_seq': latency_per_seq,
    })

    artifact_paths = [
        config_path,
        metrics_path,
        timings_path,
        predictions_path,
        report_path,
        model_path,
    ]
    manifest_path = result_dir / 'manifest.json'
    write_json(manifest_path, build_manifest(artifact_paths))

    index_record = {
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'model': MODEL_NAME,
        'dataset': DATASET,
        'run_id': run_id,
        'result_dir': str(result_dir),
        'model_dir': str(model_dir),
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'accuracy': accuracy,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
    }
    append_jsonl(Path('results') / 'experiments_index.jsonl', index_record)

    if CONFIG.get('update_standard_results', False):
        # Archivos planos para compatibilidad con scripts comparadores antiguos.
        standard_model_dir = ensure_dir(Path('models') / 'isolation_forest')
        standard_results_dir = ensure_dir(Path('results'))

        with open(standard_model_dir / f'{DATASET}_model.pkl', 'wb') as f:
            pickle.dump(model_artifact, f)
        write_json(standard_results_dir / f'IF_{DATASET}_results.json', metrics)
        print("\n⚠️ Se actualizaron archivos estándar/latest porque update_standard_results=True.")
    else:
        print("\n✅ No se sobrescribieron archivos estándar/latest.")
        print("   Para actualizar results/IF_DATASET_results.json, pon update_standard_results=True.")

    print("\nArtefactos guardados:")
    print(f"  Modelo:       {model_path}")
    print(f"  Métricas:     {metrics_path}")
    print(f"  Config:       {config_path}")
    print(f"  Predicciones: {predictions_path}")
    print(f"  Reporte:      {report_path}")
    print(f"  Manifest:     {manifest_path}")


if __name__ == '__main__':
    main()