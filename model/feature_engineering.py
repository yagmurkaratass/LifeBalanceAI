"""LifeBalance AI için Pipeline içinde kullanılan özellik mühendisliği adımları."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


BMI_FEATURE = "BMI"


class BMIAdder(BaseEstimator, TransformerMixin):
    """16 sütunlu girdiye ``BMI = Weight / Height²`` özelliğini ekler.

    Transformer sütun adlarını korumak için pandas DataFrame bekler. Kullanıcıdan
    ayrı bir BKİ alanı istemez ve mevcut bir BKİ sütununun dışarıdan verilmesini
    kabul etmek yerine değeri her zaman boy ve kilodan yeniden hesaplar.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "BMIAdder":
        frame = self._validate_frame(X)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = self._validate_frame(X)
        result = frame.copy()
        heights = pd.to_numeric(result["Height"], errors="raise")
        weights = pd.to_numeric(result["Weight"], errors="raise")
        if (~np.isfinite(heights)).any() or (heights <= 0).any():
            raise ValueError("Height sonlu ve sıfırdan büyük olmalıdır.")
        if (~np.isfinite(weights)).any():
            raise ValueError("Weight sonlu olmalıdır.")
        result[BMI_FEATURE] = weights / heights.pow(2)
        return result

    def get_feature_names_out(
        self,
        input_features: Sequence[str] | None = None,
    ) -> np.ndarray:
        if input_features is None:
            if not hasattr(self, "feature_names_in_"):
                raise ValueError("BMIAdder önce fit edilmelidir.")
            base = self.feature_names_in_
        else:
            base = np.asarray(input_features, dtype=object)
        return np.append(base[base != BMI_FEATURE], BMI_FEATURE)

    @staticmethod
    def _validate_frame(X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("BMIAdder sütun adları olan bir pandas DataFrame bekler.")
        missing = [column for column in ["Height", "Weight"] if column not in X.columns]
        if missing:
            raise ValueError(f"BKİ hesabı için eksik sütunlar: {', '.join(missing)}")
        return X
