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
import time
from lightgbm import LGBMClassifier
from src.features.feature_engineering import IEEEFeatureTransformer
from src.monitoring.metrics import record_training_metrics, training_errors

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)



def get_df(data_path: str = "data/processed/fraud_table"):
    """Carrega dataset de treino a partir de uma Delta Table.

    Args:
        data_path: Caminho da tabela na camada processed.

    Returns:
        tuple[pd.DataFrame, int]: Dados em memória e versão da tabela Delta.
    """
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
    data_path: str = "data/processed/fraud_table",
    test_size: float = 0.2,
    random_state: int = 42,
    version_type: str = "production"
) -> str:
    """
    Treina o pipeline completo e registra no MLflow.
    
    Args:
        version_type: "preview" para teste/validação, "production" para versão definitiva
    
    Returns:
        str: Run ID do MLflow
        
    Raises:
        Exception: Propaga erros durante treinamento
    """
    registered_name = f"Fraud-Detection-Pipeline"
    if version_type == "production":
        registered_name += "-Production"
    
    try:
        # ========== SETUP ==========
        mlflow.set_tracking_uri("http://mlflow_server:5000")
        mlflow.set_experiment("fraud-detection-datathon")
        
        # ========== CARREGAMENTO DE DADOS ==========
        logger.info(f"📥 Carregando dados de: {data_path}")
        try:
            df, data_version = get_df(data_path)
            logger.info(f"✅ Dados carregados! Shape: {df.shape} | Versão: {data_version}")
        except FileNotFoundError as e:
            logger.error(f"❌ Arquivo não encontrado: {data_path}")
            training_errors.labels(model_type=model_class.__name__, error_type="FileNotFoundError").inc()
            raise
        except Exception as e:
            logger.error(f"❌ Erro ao carregar dados: {e}")
            training_errors.labels(model_type=model_class.__name__, error_type="DataLoadError").inc()
            raise

        # ========== PREPARAÇÃO DE DADOS ==========
        try:
            logger.info("🔧 Preparando dados...")
            METADATA = ['TransactionID', 'event_timestamp']
            
            if target_col not in df.columns:
                raise ValueError(f"Coluna alvo '{target_col}' não encontrada no dataset")
            
            X = df.drop(columns=[target_col] + METADATA, errors='ignore')
            y = df[target_col]
            
            logger.info(f"   - Features: {X.shape[1]} | Amostras: {X.shape[0]}")
            logger.info(f"   - Distribuição: {y.value_counts().to_dict()}")
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state, stratify=y
            )
            logger.info(f"✅ Dados preparados! Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
        except Exception as e:
            logger.error(f"❌ Erro na preparação de dados: {e}")
            training_errors.labels(model_type=model_class.__name__, error_type="DataPreparationError").inc()
            raise

        # ========== CONSTRUÇÃO DO PIPELINE ==========
        try:
            logger.info("🔨 Construindo pipeline...")
            pipeline = Pipeline([
                ('preprocessor', IEEEFeatureTransformer()),
                ('classifier', model_class(**model_params))
            ])
            logger.info("✅ Pipeline construído")
        except Exception as e:
            logger.error(f"❌ Erro ao construir pipeline: {e}")
            training_errors.labels(model_type=model_class.__name__, error_type="PipelineConstructionError").inc()
            raise

        # ========== TREINAMENTO E LOGGING ==========
        with mlflow.start_run(run_name=model_name) as run:
            try:
                logger.info(f"🏷️  Versão: {version_type.upper()}")
                logger.info(f"🎯 Registrando no MLflow como: {registered_name}")
                
                # Tags e parâmetros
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

                # ========== TREINAMENTO DO MODELO ==========
                logger.info(f"🚀 Iniciando treinamento do modelo...")
                start_time = time.time()
                
                pipeline.fit(X_train, y_train)
                training_time = time.time() - start_time
                logger.info(f"✅ Treinamento concluído em {training_time:.2f}s")

                # ========== AVALIAÇÃO ==========
                logger.info("📊 Avaliando modelo...")
                y_probs = pipeline.predict_proba(X_test)[:, 1]
                y_pred = (y_probs > 0.5).astype(int)

                metrics = {
                    "auc": roc_auc_score(y_test, y_probs),
                    "auprc": average_precision_score(y_test, y_probs),
                    "precision": precision_score(y_test, y_pred),
                    "recall": recall_score(y_test, y_pred),
                    "f1": f1_score(y_test, y_pred),
                }
                
                logger.info(f"   - AUC: {metrics['auc']:.4f}")
                logger.info(f"   - AUPRC: {metrics['auprc']:.4f}")
                logger.info(f"   - F1: {metrics['f1']:.4f}")
                logger.info(f"   - Precision: {metrics['precision']:.4f}")
                logger.info(f"   - Recall: {metrics['recall']:.4f}")
                
                mlflow.log_metrics(metrics)

                # ========== MÉTRICAS PROMETHEUS ==========
                try:
                    record_training_metrics({
                        'duration': training_time,
                        'f1_score': metrics['f1'],
                        'precision': metrics['precision'],
                        'recall': metrics['recall'],
                        'roc_auc': metrics['auc'],
                        'n_samples': X_train.shape[0],
                        'n_features': X_train.shape[1],
                        'model_type': model_class.__name__,
                        'version_type': version_type
                    })
                except Exception as e:
                    logger.warning(f"⚠️  Erro ao registrar métricas Prometheus: {e}")

                # ========== REGISTRO DO MODELO ==========
                logger.info("💾 Registrando modelo...")
                sample_input = X_test.head(10).copy()
                for col in sample_input.select_dtypes(include=['object']).columns:
                    sample_input[col] = sample_input[col].astype(str)

                signature = infer_signature(sample_input, y_pred[:10])
                
                mlflow.sklearn.log_model(
                    sk_model=pipeline,
                    artifact_path="model",
                    signature=signature,
                    registered_model_name=registered_name
                )
                logger.info(f"✅ Modelo registrado como: {registered_name}")

                # ========== SUCESSO ==========
                logger.info(f"🎉 Treinamento concluído com sucesso!")
                logger.info(f"   - Run ID: {run.info.run_id}")
                logger.info(f"   - Tempo total: {training_time:.2f}s")

                return run.info.run_id

            except Exception as e:
                logger.error(f"❌ Erro durante o treinamento: {str(e)}", exc_info=True)
                mlflow.log_param("error_message", str(e))
                training_errors.labels(model_type=model_class.__name__, error_type=type(e).__name__).inc()
                mlflow.end_run(status="FAILED")
                raise

    except Exception as e:
        logger.error(f"💥 Falha crítica no processo de treinamento: {str(e)}", exc_info=True)
        training_errors.labels(model_type=model_class.__name__, error_type=type(e).__name__).inc()
        raise
    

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