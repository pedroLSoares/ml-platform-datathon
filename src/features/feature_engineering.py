from sklearn.base import BaseEstimator, TransformerMixin

class IEEEFeatureTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        # Expandimos a lista com base no erro do LightGBM
        self.cat_columns = [
            'id_31', 'DeviceInfo', 'R_emaildomain', 'P_emaildomain',
            'ProductCD', 'card4', 'card6', 'DeviceType'
        ] 
        # Adicionamos as colunas M1 até M9 programaticamente
        self.cat_columns += [f'M{i}' for i in range(1, 10)]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.cat_columns:
            if col in X.columns:
                X[col] = X[col].fillna("Unknown").astype('category')
                X[f"{col}_encoded"] = X[col].cat.codes
                X = X.drop(columns=[col])
        return X