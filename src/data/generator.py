import pandas as pd
import numpy as np
import os
from deltalake.writer import write_deltalake 

def generate_fraud_data(n_samples=5000, fraud_ratio=0.01):
    # ... (sua lógica de geração permanece idêntica e correta) ...
    np.random.seed(42)
    n_frauds = int(n_samples * fraud_ratio)
    n_normals = n_samples - n_frauds
    v_cols = [f'V{i}' for i in range(1, 29)]
    
    data_normal = np.random.normal(loc=0, scale=1, size=(n_normals, 28))
    data_fraud = np.random.normal(loc=1.5, scale=2, size=(n_frauds, 28))
    
    df_v_normal = pd.DataFrame(data_normal, columns=v_cols)
    df_v_fraud = pd.DataFrame(data_fraud, columns=v_cols)

    df_v_normal['Time'] = np.random.uniform(0, 172800, n_normals)
    df_v_normal['Amount'] = np.random.exponential(scale=100, size=n_normals)
    df_v_normal['Class'] = 0

    df_v_fraud['Time'] = np.random.uniform(0, 172800, n_frauds)
    df_v_fraud['Amount'] = np.random.exponential(scale=250, size=n_frauds)
    df_v_fraud['Class'] = 1

    df = pd.concat([df_v_normal, df_v_fraud]).sample(frac=1).reset_index(drop=True)
    cols_order = ['Time'] + v_cols + ['Amount', 'Class']
    return df[cols_order]

if __name__ == "__main__":
    # Caminhos
    output_csv = "data/raw/fraud_data_dev.csv"
    output_delta = "data/raw/fraud_table" # Delta é uma pasta, não um arquivo
    
    print(f"🚀 Gerando dados sintéticos...")
    df = generate_fraud_data(n_samples=10000)
    
    # 1. Salva CSV (Opcional, bom para inspeção rápida)
    df.to_csv(output_csv, index=False)
    
    # 2. Salva Delta Table (O padrão Ouro de MLE)
    # mode="overwrite" garante que se você rodar de novo, ele atualiza a tabela
    write_deltalake(output_delta, df, mode="overwrite")
    
    print(f"✅ Sucesso!")
    print(f"📂 CSV salvo em: {output_csv}")
    print(f"📦 Delta Table salva em: {output_delta}")
    print(f"📊 Fraudes: {df['Class'].sum()} ({df['Class'].mean()*100:.2f}%)")