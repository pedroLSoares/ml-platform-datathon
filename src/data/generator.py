import pandas as pd
import numpy as np
import os
from src.data.lake_store import LakeStore

def generate_synthetic_data(n_samples=5000, fraud_ratio=0.03):
    """
    Gera dados sintéticos com schema semelhante ao IEEE-CIS Fraud.

    Args:
        n_samples: Quantidade total de linhas a gerar.
        fraud_ratio: Fração esperada da classe fraudulenta (0-1).

    Returns:
        pd.DataFrame: Dataset embaralhado pronto para testes de pipeline.
    """
    np.random.seed(42)
    
    # 1. Definindo as proporções
    n_frauds = int(n_samples * fraud_ratio)
    n_normals = n_samples - n_frauds
    
    # 2. Gerando colunas numéricas base
    data = {
        'TransactionID': np.arange(n_samples),
        'isFraud': [0] * n_normals + [1] * n_frauds,
        'TransactionDT': np.random.randint(86400, 86400*30, n_samples),
        'TransactionAmt': np.concatenate([
            np.random.normal(100, 50, n_normals),
            np.random.normal(500, 200, n_frauds) # Fraudes costumam ser mais caras
        ]),
        'dist1': np.random.uniform(0, 100, n_samples),
        'C1': np.random.randint(1, 10, n_samples),
        'C2': np.random.randint(1, 10, n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # 3. Gerando as colunas de "Texto" (os vilões que o Transformer limpa)
    browsers = ['chrome 62.0 for android', 'safari 11.0', 'Trident/7.0', 'edge 15.0', None]
    devices = ['Windows', 'iOS Device', 'MacOS', 'Samsung SM-G935F', None]
    emails = ['gmail.com', 'outlook.com', 'yahoo.com', 'anonymous.com', None]
    
    df['id_31'] = np.random.choice(browsers, n_samples)
    df['DeviceInfo'] = np.random.choice(devices, n_samples)
    df['R_emaildomain'] = np.random.choice(emails, n_samples)
    
    # Adicionando as colunas M1-M9 (booleans representados como T/F/None)
    for i in range(1, 10):
        df[f'M{i}'] = np.random.choice(['T', 'F', None], n_samples)

    # Adicionando colunas que costumam vir nulas (para testar o MLflow Signature)
    df['id_23'] = None
    df['id_23'] = df['id_23'].astype(str)
    df['id_27'] = np.random.choice(['Found', 'NotFound', None], n_samples)
    df['id_27'] = df['id_27'].astype(str)

    # Embaralhar
    text_cols = ['id_31', 'DeviceInfo', 'R_emaildomain', 'id_23', 'id_27'] + [f'M{i}' for i in range(1, 10)]
    for col in text_cols:
        df[col] = df[col].astype(str).replace('None', np.nan) 
        # O replace garante que o Delta veja como string, mas o Feast entenda como nulo se precisar

    # Embaralhar
    return df.sample(frac=1).reset_index(drop=True)

if __name__ == "__main__":
    # Garantir que as pastas existem
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    output_delta = "data/processed/fraud_table"
    
    print(f"🚀 Gerando {1000} amostras para Smoke Test...")
    df = generate_synthetic_data(n_samples=1000)
    
    # Ajustando Dtypes para evitar erros de objeto puro onde possível
    # Mas mantendo strings para testar o Transformer
    
    print(f"📦 Salvando Delta Table em: {output_delta}")
    
    # mode="overwrite" é essencial para o CI/CD poder rodar várias vezes
    lakeStore = LakeStore(
        storage_path=""
    )
    print(f"💾 Sample {df.head()}.")
    lakeStore.save(df, output_delta, mode="overwrite")
    
    print(f"✅ Dados prontos para o Pipeline!")
    print(f"📊 Schema gerado: {list(df.columns[:10])}...")
    print(f"🚨 Target (isFraud) detectado: {df['isFraud'].sum()} casos.")