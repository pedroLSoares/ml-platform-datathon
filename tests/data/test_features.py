import pytest
import pandas as pd
import numpy as np
from src.features.feature_engineering import IEEEFeatureTransformer

def test_transformer_cleans_browser_correctly():
    """Testa se o transformer agrupa browsers legados corretamente."""
    transformer = IEEEFeatureTransformer()
    df = pd.DataFrame({'id_31': ['Chrome 62.0 for android', 'Trident/7.0', None]})
    
    transformed_df = transformer.transform(df)
    
    # Verificações
    assert transformed_df['id_31'].iloc[0] == 'chrome'
    assert transformed_df['id_31'].iloc[1] == 'ie'
    assert transformed_df['id_31'].iloc[2] == 'missing'

def test_transformer_handles_empty_amounts():
    """Garante que valores nulos no Amount não quebram o pipeline."""
    transformer = IEEEFeatureTransformer()
    df = pd.DataFrame({
        'TransactionAmt': [100.0, np.nan], 
        'dist1': [10.0, 10.0],
        'TransactionDT': [12345, 12346]
    })
    
    # O transformer deve rodar sem erros
    transformed_df = transformer.transform(df)
    assert not transformed_df['amt_scaled'].isnull().any()