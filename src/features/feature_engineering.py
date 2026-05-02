from sklearn.base import BaseEstimator, TransformerMixin

class IEEEFeatureTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        """Define colunas categóricas que serão codificadas no `transform`."""
        # Lista expandida de categorias que o MLflow reclamou
        self.cat_columns = [
            'id_31', 'DeviceInfo', 'R_emaildomain', 'P_emaildomain',
            'ProductCD', 'card4', 'card6', 'DeviceType'
        ] 
        self.cat_columns += [f'M{i}' for i in range(1, 10)]

    def fit(self, X, y=None):
        """Mantém compatibilidade com API scikit-learn (fit sem estado)."""
        return self

    def transform(self, X):
        """Aplica encoding categórico e normalização básica de tipos.

        - Converte categorias em códigos inteiros.
        - Preenche valores ausentes remanescentes com zero.
        - Reduz float64 para float32 para diminuir custo e ruído de schema.
        """
        X = X.copy()
        
        # 1. Tratar Colunas Categóricas
        for col in self.cat_columns:
            if col in X.columns:
                # Preenche nulos com 'Unknown' antes de converter para códigos
                X[col] = X[col].fillna("Unknown").astype('category')
                X[f"{col}_encoded"] = X[col].cat.codes
                X = X.drop(columns=[col])
        
        # 2. A BALA DE PRATA: Tratar todas as colunas numéricas (V1, V2, C1, D1, etc.)
        # Preenchemos qualquer NaN restante com 0
        X = X.fillna(0)
        
        # 3. Garantir que tudo seja float32 ou int64 (evita erro de 'Object' no Delta)
        for col in X.select_dtypes(include=['float64']).columns:
            X[col] = X[col].astype('float32')
            
        return X
