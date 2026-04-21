import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class IEEEFeatureTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.cat_columns = []

    def fit(self, X, y=None):
        self.cat_columns = X.select_dtypes(include=['object', 'category']).columns.tolist()
        return self

    def transform(self, X):
        X = X.copy()

        for col in self.cat_columns:
            if col in X.columns:
                X[col] = X[col].astype('category').cat.codes
        
        return X