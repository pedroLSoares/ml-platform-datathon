import logging
import pandas as pd
import mlflow
import mlflow.sklearn
from deltalake import DeltaTable
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    f1_score, precision_score, recall_score, 
    roc_auc_score, average_precision_score
)
from mlflow.models.signature import infer_signature

# Import do seu transformer que garante a paridade Treino-Produção
from src.features.feature_engineering import IEEEFeatureTransformer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def get_df(data_path: str = "data/processed/fraud_table"):
    """ Lê a Delta Table da camada processed """
    try:
        logger.info(f"Lendo dados para treino de: {data_path}")
        from deltalake import DeltaTable
        dt = DeltaTable(data_path)
        return dt.to_pandas()
    except Exception as e:
        logger.error(f"Erro ao ler tabela processed: {e}")
        raise

def train_and_log(
    target_col: str,
    model_name: str,
    model_class,
    model_params: dict,
    data_path: str = "data/gold/fraud_features",
    test_size: float = 0.2,
    random_state: int = 42,
) -> str:
    """
    Treina o pipeline completo e registra no MLflow.
    """
    # 1. Carregamento simplificado
    df = get_df(data_path)
    
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Split Estratificado para manter a proporção de 2.65% de fraude
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # 2. Definição do Pipeline 
    # Mesmo com dados Gold, o Pipeline é vital para o Scaling e o deploy na API
    pipeline = Pipeline([
        ('preprocessor', IEEEFeatureTransformer()),
        ('classifier', model_class(**model_params))
    ])

    with mlflow.start_run(run_name=model_name) as run:
        # Log de Tags de Governança
        mlflow.set_tag("context", "datathon-fase05")
        mlflow.set_tag("data_layer", "gold")
        
        # Log de Parâmetros
        mlflow.log_params(model_params)
        mlflow.log_param("n_features", X_train.shape[1])

        # 3. Treinamento
        logger.info(f"Iniciando treinamento: {model_name}")
        pipeline.fit(X_train, y_train)

        # 4. Avaliação
        y_probs = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_probs > 0.5).astype(int)

        metrics = {
            "auc": roc_auc_score(y_test, y_probs),
            "auprc": average_precision_score(y_test, y_probs), # Métrica de Ouro
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
        }
        mlflow.log_metrics(metrics)

        # 5. Registro do Modelo com Assinatura (Schema)
        signature = infer_signature(X_test.head(10), y_pred[:10])
        
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            signature=signature,
            registered_model_name="Fraud-Detection-Pipeline"
        )

        logger.info(f"✅ Treino Finalizado. Run ID: {run.info.run_id}")
        logger.info(f"Métricas principais: AUC={metrics['auc']:.4f} | AUPRC={metrics['auprc']:.4f}")

        return run.info.run_id