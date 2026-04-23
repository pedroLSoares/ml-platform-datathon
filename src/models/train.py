import logging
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
import argparse
import sys
from lightgbm import LGBMClassifier
from src.features.feature_engineering import IEEEFeatureTransformer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)



def get_df(data_path: str = "data/processed/fraud_table"):
    """ Lê a Delta Table da camada processed """
    # env = os.environ.get("ENVIRONMENT", "production").lower()
    
    # if env == "dev":
    #     logger.info("🔧 Modo DEV detectado - usando dados sintéticos")
    #     from src.data.generator import generate_fraud_data
    #     df = generate_fraud_data(n_samples=5000)
    #     return df, 0  # versão 0 para dados sintéticos
    
    try:
        logger.info(f"Lendo dados para treino de: {data_path}")
        
        dt = DeltaTable(data_path)
        version = dt.version()


        return dt.to_pandas(), version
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
    version_type: str = "production"
) -> str:
    """
    Treina o pipeline completo e registra no MLflow.
    
    Args:
        version_type: "preview" para teste/validação, "production" para versão definitiva
    """
    df, data_version = get_df(data_path)
    METADATA = ['TransactionID', 'event_timestamp']
    
    X = df.drop(columns=[target_col] + METADATA)
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipeline = Pipeline([
        ('preprocessor', IEEEFeatureTransformer()),
        ('classifier', model_class(**model_params))
    ])

    # Define o nome do modelo registrado baseado no tipo de versão
    registered_name = f"Fraud-Detection-Pipeline-{version_type.capitalize()}"
    if version_type == "preview":
        logger.info("📝 Treinando versão PREVIEW do modelo")
    else:
        logger.info("🚀 Treinando versão PRODUCTION do modelo")

    with mlflow.start_run(run_name=model_name) as run:
        mlflow.set_tags({
        "model_type": "classification",
        "framework": "lightgbm",
        "risk_level": "high",
        "training_data_version": str(data_version),
        "version_type": version_type,
        })
        

        mlflow.log_params(model_params)
        mlflow.log_param("n_features", X_train.shape[1])
        mlflow.log_param("test_size", test_size)
        mlflow.log_param("random_state", random_state)

        # 3. Treinamento
        logger.info(f"Iniciando treinamento: {model_name}")
        pipeline.fit(X_train, y_train)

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
        sample_input = X_test.head(10).copy()
        print(f"Sample input para inferência:\n{sample_input.head()}")
        for col in sample_input.select_dtypes(include=['object']).columns:
            sample_input[col] = sample_input[col].astype(str)

        signature = infer_signature(sample_input, y_pred[:10])
        
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            signature=signature,
            registered_model_name=registered_name
        )

        logger.info(f"✅ Treino Finalizado. Run ID: {run.info.run_id}")
        logger.info(f"Métricas principais: AUC={metrics['auc']:.4f} | AUPRC={metrics['auprc']:.4f}")

        return run.info.run_id
    

def run_cli():
    """
    Interface de linha de comando para o treinamento do modelo.
    Permite configurar parâmetros essenciais sem alterar o código.
    """
    parser = argparse.ArgumentParser(description="Pipeline de Treinamento - IEEE-CIS Fraud Detection")

    parser.add_argument("--data-path", type=str, default="data/processed/fraud_table", 
                        help="Caminho para a Delta Table processada")
    parser.add_argument("--model-name", type=str, default="lgbm_fraud_detection", 
                        help="Nome do experimento no MLflow")
    parser.add_argument("--version-type", type=str, default="production", choices=["preview", "production"],
                        help="Tipo de versão: 'preview' para teste, 'production' para versão definitiva")
    
    parser.add_argument("--learning-rate", type=float, default=0.05, help="Taxa de aprendizado")
    parser.add_argument("--random-state", type=int, default=42, help="Semente de aleatoriedade")

    args = parser.parse_args()

    lgbm_params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": args.learning_rate,
        "scale_pos_weight": 36,  # Ajuste para desbalanceamento (2.65%)
        "verbose": -1,
        "random_state": args.random_state
    }

    try:
        logger.info("🚀 Iniciando processo via CLI...")
        
        run_id = train_and_log(
            target_col="isFraud",
            model_name=args.model_name,
            model_class=LGBMClassifier,
            model_params=lgbm_params,
            data_path=args.data_path,
            random_state=args.random_state,
            version_type=args.version_type
        )
        
        logger.info(f"✨ Treinamento concluído com sucesso! Run ID: {run_id}")
        
    except Exception as e:
        logger.error(f"💥 Falha crítica na execução: {e}")
        e.with_traceback()
        sys.exit(1)

if __name__ == "__main__":
    run_cli()