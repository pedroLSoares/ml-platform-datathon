from pydantic import BaseModel, Field


class DataTransformRequest(BaseModel):
    """Request para acionar transformação de dataset"""
    raw_s3_path: str = Field(
        default="s3://fraud-lake/raw/train_transaction.csv",
        description="Caminho S3 do arquivo RAW"
    )
    gold_path: str = Field(
        default="gold/fraud_table",
        description="Caminho de destino da tabela Gold"
    )
    limit: int = Field(
        default=50000,
        ge=1,
        le=1000000,
        description="Número máximo de linhas a processar"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "raw_s3_path": "s3://fraud-lake/raw/train_transaction.csv",
                "gold_path": "gold/fraud_table",
                "limit": 50000
            }
        }
