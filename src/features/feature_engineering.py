import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import RobustScaler
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class IEEEFeatureTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        """
        Transformer robusto para o dataset IEEE-CIS.
        Encapsula limpeza de strings, engenharia temporal e scaling.
        """
        self.scaler = RobustScaler()
        self.target_cols = ['TransactionAmt', 'dist1']
        self.cat_cols = ['ProductCD', 'card4', 'card6', 'P_emaildomain', 
                         'DeviceType', 'DeviceInfo', 'id_31', 'addr1']
        
    def fit(self, X, y=None):
        # O Scaler aprende a distribuição de valores e distâncias
        # Usamos RobustScaler porque vimos que TransactionAmt tem muitos outliers
        self.scaler.fit(X[self.target_cols].fillna(0))
        return self

    def _reduce_mem_usage(self, df):
        """ Otimização de memória para lidar com o volume do IEEE-CIS """
        for col in df.columns:
            if df[col].dtype != object:
                df[col] = pd.to_numeric(df[col], downcast='float')
        return df

    def _clean_browser(self, browser):
        if pd.isna(browser): return 'missing'
        browser = str(browser).lower()
        if 'chrome' in browser: return 'chrome'
        if 'safari' in browser: return 'safari'
        if 'ie' in browser or 'trident' in browser: return 'ie'
        if 'firefox' in browser: return 'firefox'
        return 'other'

    def _clean_device(self, device):
        if pd.isna(device): return 'missing'
        device = str(device).lower()
        if 'windows' in device: return 'windows'
        if 'ios' in device or 'iphone' in device: return 'ios'
        if 'mac' in device: return 'macos'
        if 'samsung' in device or 'sm-' in device: return 'samsung'
        return 'other_android'

    def transform(self, X):
        logger.info("Iniciando transformação de features...")
        X = X.copy()
        
        # 1. Engenharia Temporal (Baseado no TransactionDT)
        # Transformando o contador de segundos em ciclos de 24h
        X['hour'] = (X['TransactionDT'] // 3600) % 24
        X['hour_sin'] = np.sin(2 * np.pi * X['hour'] / 24)
        X['hour_cos'] = np.cos(2 * np.pi * X['hour'] / 24)
        
        # 2. Scaling de colunas numéricas
        X[self.target_cols] = self.scaler.transform(X[self.target_cols].fillna(0))
        
        # 3. Limpeza de Strings (Nossa vantagem competitiva na EDA)
        if 'id_31' in X.columns:
            X['id_31'] = X['id_31'].apply(self._clean_browser)
        if 'DeviceInfo' in X.columns:
            X['DeviceInfo'] = X['DeviceInfo'].apply(self._clean_device)
            
        # 4. Feature de Interação: O "Alvo" do Produto C
        # Vimos que fraudes em 'C' tendem a ter valores > 50
        X['is_high_risk_product_c'] = ((X['ProductCD'] == 'C') & (X['TransactionAmt'] > 50)).astype(int)
        
        # 5. Preparação para o LightGBM (Categorical conversion)
        for col in self.cat_cols:
            if col in X.columns:
                X[col] = X[col].fillna('missing').astype('category')
        
        # 6. Drop de colunas ruidosas ou redundantes
        cols_to_drop = ['TransactionDT', 'hour', 'TransactionID']
        X = X.drop(columns=[c for c in cols_to_drop if c in X.columns])
        
        # 7. Redução de Memória para o Treino
        X = self._reduce_mem_usage(X)
        
        logger.info(f"Transformação concluída. Shape final: {X.shape}")
        return X