import pandas as pd

import numpy as np
import unittest
from sklearn.model_selection import train_test_split

from UAS.pipeline import (pca_data, prepare_fit_validation_test, prepare_pca_scenario,
                          scale_data, split_data, tuning_split)


class PipelineTests(unittest.TestCase):
    def test_split_is_stratified_reproducible_and_deduplicated(self):
        frame = pd.DataFrame({"feature": range(100), "Class": [0] * 90 + [1] * 10})
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)

        first = split_data(frame)
        second = split_data(frame)

        self.assertEqual(first["manifest"]["duplicates_removed"], 1)
        self.assertEqual(first["manifest"]["train_rows"], 80)
        self.assertEqual(first["manifest"]["test_rows"], 20)
        self.assertEqual(first["y_train"].value_counts().to_dict(), {0: 72, 1: 8})
        pd.testing.assert_series_equal(first["y_test"], second["y_test"])


    def test_transforms_fit_training_only(self):
        train = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]])
        test = np.array([[10.0, 10.0]])
        train_scaled, test_scaled, scaler = scale_data(train, test)
        np.testing.assert_array_equal(scaler.data_max_, [1.0, 1.0])
        self.assertGreater(test_scaled.max(), 1)
        train_pca, test_pca, pca = pca_data(train_scaled, test_scaled, 0.95)
        self.assertEqual(train_pca.shape[1], pca.n_components_)
        self.assertEqual(test_pca.shape, (1, pca.n_components_))

    def test_tuning_validation_is_disjoint_and_scaler_uses_fit_subset(self):
        X = pd.DataFrame({"x": range(100)})
        y = pd.Series([0] * 90 + [1] * 10)
        X_fit, X_val, y_fit, y_val, scaler = tuning_split(X, y)
        self.assertEqual(len(X_fit), 80)
        self.assertEqual(len(X_val), 20)
        self.assertEqual(y_fit.sum() + y_val.sum(), y.sum())
        expected_fit, _, _, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        np.testing.assert_array_equal(scaler.data_max_, expected_fit.max().to_numpy())

    def test_pca_validation_transform_is_fit_on_inner_training_only(self):
        X = pd.DataFrame({"x": np.arange(20, dtype=float), "z": np.arange(20, dtype=float) ** 2})
        y = pd.Series([0] * 16 + [1] * 4)
        prepared = prepare_pca_scenario(X, X.iloc[:2], y)
        self.assertEqual(prepared["validation_indices"].size, 4)
        self.assertEqual(prepared["validation_features"].shape[0], 4)
        self.assertEqual(prepared["test_features"].shape[0], 2)
        self.assertEqual(prepared["inner_pca"].n_samples_, 16)

    def test_validation_and_test_use_scaler_fitted_on_fit_subset(self):
        X_train = pd.DataFrame({"x": np.arange(100, dtype=float)})
        y_train = pd.Series([0] * 90 + [1] * 10)
        X_test = pd.DataFrame({"x": [200.0]})
        prepared = prepare_fit_validation_test(X_train, X_test, y_train)
        self.assertEqual(prepared["scaler"].data_max_[0], 99.0)
        self.assertGreater(prepared["test_features"][0, 0], 1.0)


if __name__ == "__main__":
    unittest.main()
