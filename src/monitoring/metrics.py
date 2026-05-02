"""
Módulo centralizado de métricas Prometheus
Exporta métricas para Grafana
"""
from prometheus_client import Counter, Gauge, Histogram, generate_latest

# ============= MÉTRICAS DE TREINAMENTO =============
training_duration_seconds = Histogram(
    'model_training_duration_seconds',
    'Tempo de treinamento do modelo em segundos',
    buckets=(10, 30, 60, 120, 300, 600, 1800)
)

training_f1_score = Gauge(
    'model_training_f1_score',
    'F1 Score do modelo no set de teste'
)

training_precision_score = Gauge(
    'model_training_precision_score',
    'Precision do modelo no set de teste'
)

training_recall_score = Gauge(
    'model_training_recall_score',
    'Recall do modelo no set de teste'
)

training_roc_auc_score = Gauge(
    'model_training_roc_auc_score',
    'ROC AUC do modelo no set de teste'
)

training_samples = Gauge(
    'model_training_samples',
    'Número de amostras usadas no treinamento'
)

training_features = Gauge(
    'model_training_features',
    'Número de features usadas no treinamento'
)

training_executions = Counter(
    'model_training_executions_total',
    'Total de execuções de treinamento',
    ['model_type', 'version_type']
)

training_errors = Counter(
    'model_training_errors_total',
    'Total de erros durante treinamento',
    ['model_type', 'error_type']
)

# ============= MÉTRICAS DE INFERÊNCIA =============
inference_duration_seconds = Histogram(
    'model_inference_duration_seconds',
    'Tempo de inferência em segundos',
    buckets=(0.01, 0.05, 0.1, 0.5, 1.0, 5.0),
    labelnames=['model_version']
)

inference_requests_total = Counter(
    'model_inference_requests_total',
    'Total de requisições de inferência',
    ['model_version', 'prediction_class']
)

inference_fraud_probability = Histogram(
    'model_inference_fraud_probability',
    'Distribuição das probabilidades de fraude',
    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    labelnames=['model_version']
)

inference_errors = Counter(
    'model_inference_errors_total',
    'Total de erros durante inferência',
    ['model_version', 'error_type']
)

# ============= MÉTRICAS DE DATA DRIFT =============
data_drift_share = Gauge(
    'data_drift_share',
    'Percentual de features com drift detectado',
    labelnames=['drift_type']
)

data_drift_features_drifted = Gauge(
    'data_drift_features_drifted',
    'Número de features com drift',
)

data_drift_features_total = Gauge(
    'data_drift_features_total',
    'Número total de features monitoradas',
)

data_drift_checks = Counter(
    'data_drift_checks_total',
    'Total de verificações de drift executadas',
)

data_drift_alerts = Counter(
    'data_drift_alerts_total',
    'Total de alertas de drift disparados',
    labelnames=['severity']
)

# ============= MÉTRICAS DE AVALIAÇÃO RAG (RAGAS) =============
ragas_faithfulness = Gauge(
    'ragas_faithfulness',
    'Score RAGAS de faithfulness — resposta fundamentada no contexto'
)

ragas_answer_relevancy = Gauge(
    'ragas_answer_relevancy',
    'Score RAGAS de answer relevancy — resposta relevante para a pergunta'
)

ragas_context_precision = Gauge(
    'ragas_context_precision',
    'Score RAGAS de context precision — contextos recuperados são pertinentes'
)

ragas_context_recall = Gauge(
    'ragas_context_recall',
    'Score RAGAS de context recall — contextos cobrem a resposta esperada'
)

ragas_evaluation_runs = Counter(
    'ragas_evaluation_runs_total',
    'Total de avaliações RAGAS executadas'
)

last_ragas_evaluation_timestamp = Gauge(
    'last_ragas_evaluation_timestamp_seconds',
    'Timestamp da última avaliação RAGAS'
)

# ============= MÉTRICAS GERAIS =============
last_training_timestamp = Gauge(
    'last_training_timestamp_seconds',
    'Timestamp do último treinamento bem-sucedido'
)

last_drift_check_timestamp = Gauge(
    'last_drift_check_timestamp_seconds',
    'Timestamp da última verificação de drift'
)


def record_training_metrics(metrics_dict: dict):
    """
    Registra métricas de treinamento
    
    Args:
        metrics_dict: {
            'duration': float,
            'f1_score': float,
            'precision': float,
            'recall': float,
            'roc_auc': float,
            'n_samples': int,
            'n_features': int,
            'model_type': str,
            'version_type': str
        }
    """
    training_duration_seconds.observe(metrics_dict['duration'])
    training_f1_score.set(metrics_dict['f1_score'])
    training_precision_score.set(metrics_dict['precision'])
    training_recall_score.set(metrics_dict['recall'])
    training_roc_auc_score.set(metrics_dict['roc_auc'])
    training_samples.set(metrics_dict['n_samples'])
    training_features.set(metrics_dict['n_features'])
    training_executions.labels(
        model_type=metrics_dict['model_type'],
        version_type=metrics_dict['version_type']
    ).inc()
    last_training_timestamp.set_to_current_time()


def record_inference_metrics(duration: float, fraud_prob: float, prediction: int, model_version: str):
    """
    Registra métricas de inferência
    
    Args:
        duration: Tempo de inferência em segundos
        fraud_prob: Probabilidade de fraude
        prediction: Classe predita (0 ou 1)
        model_version: Versão do modelo
    """
    inference_duration_seconds.labels(model_version=model_version).observe(duration)
    inference_fraud_probability.labels(model_version=model_version).observe(fraud_prob)
    inference_requests_total.labels(
        model_version=str(model_version), # Garanta que é string
        prediction_class=str(prediction)  # Garanta que é string
    ).inc()


def record_drift_metrics(drift_share: float, n_drifted: int, n_total: int):
    """
    Registra métricas de data drift
    
    Args:
        drift_share: Percentual de drift (0-1)
        n_drifted: Número de features com drift
        n_total: Número total de features
    """
    data_drift_share.labels(drift_type='online').set(drift_share * 100)
    data_drift_features_drifted.set(n_drifted)
    data_drift_features_total.set(n_total)
    data_drift_checks.inc()
    last_drift_check_timestamp.set_to_current_time()
    
    # Alerta se drift > 30%
    if drift_share > 0.3:
        data_drift_alerts.labels(severity='warning').inc()
    
    # Alerta crítico se drift > 50%
    if drift_share > 0.5:
        data_drift_alerts.labels(severity='critical').inc()


def record_ragas_metrics(scores: dict) -> None:
    """Publica scores RAGAS no Prometheus para visualização no Grafana.

    Args:
        scores: dict com keys faithfulness, answer_relevancy,
                context_precision, context_recall (valores 0-1).
    """
    ragas_faithfulness.set(scores.get("faithfulness", 0.0))
    ragas_answer_relevancy.set(scores.get("answer_relevancy", 0.0))
    ragas_context_precision.set(scores.get("context_precision", 0.0))
    ragas_context_recall.set(scores.get("context_recall", 0.0))
    ragas_evaluation_runs.inc()
    last_ragas_evaluation_timestamp.set_to_current_time()


def get_metrics_text():
    """Retorna as métricas em formato Prometheus"""
    return generate_latest().decode('utf-8')
