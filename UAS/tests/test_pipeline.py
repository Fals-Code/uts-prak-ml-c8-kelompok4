import pandas as pd

import numpy as np
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from sklearn.model_selection import train_test_split

from UAS import run_falah
from UAS.pipeline import (pca_data, prepare_fit_validation_test, prepare_pca_scenario,
                          run_scenario, scale_data, split_data, tune_cnn, tuning_split)
import UAS.pipeline as pipeline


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

    def test_runner_calls_baseline_and_pca_on_the_same_split_without_class_weights(self):
        split = {"y_train": pd.Series([0, 1]), "y_test": pd.Series([0, 1])}
        features = np.array([[0.0], [1.0]])
        fake_run = Mock(side_effect=lambda scenario, *args, **kwargs: {"scenario": scenario})

        with patch.object(run_falah, "run_scenario", fake_run):
            results = run_falah.run_scenarios(split, features, features, {"filters": 16}, "out")

        self.assertEqual([result["scenario"] for result in results], ["baseline", "pca"])
        self.assertEqual([call.args[0] for call in fake_run.call_args_list], ["baseline", "pca"])
        self.assertTrue(all(call.args[3] is split["y_train"] and call.args[4] is split["y_test"]
                            for call in fake_run.call_args_list))

    def test_scenario_training_does_not_pass_class_weights(self):
        fake_model = Mock()
        fake_model.input_shape = (None, 2, 1)
        fake_model.output_shape = (None, 1)
        fake_model.fit.return_value = SimpleNamespace(history={"loss": [0.5], "val_loss": [0.6]})
        fake_model.predict.return_value = np.array([[0.2], [0.8]])
        fake_tf = SimpleNamespace(
            keras=SimpleNamespace(
                utils=SimpleNamespace(set_random_seed=Mock()),
                optimizers=SimpleNamespace(Adam=Mock(return_value=Mock())),
                callbacks=SimpleNamespace(EarlyStopping=Mock(return_value=Mock())),
            )
        )
        X_train = pd.DataFrame({"x": np.arange(20, dtype=float), "z": np.arange(20, dtype=float) ** 2})
        y_train = pd.Series([0] * 16 + [1] * 4)
        X_test = np.array([[2.0, 4.0], [18.0, 324.0]])
        y_test = pd.Series([0, 1])

        for scenario in ("baseline", "pca"):
            fake_model.reset_mock()
            fake_model.fit.return_value = SimpleNamespace(history={"loss": [0.5], "val_loss": [0.6]})
            fake_model.predict.return_value = np.array([[0.2], [0.8]])
            with patch.dict("sys.modules", {"tensorflow": fake_tf}), \
                 patch.object(pipeline, "build_cnn", return_value=fake_model), \
                 patch.object(pipeline, "runtime_metadata", return_value={}), \
                 patch.object(pipeline.joblib, "dump"), \
                 patch.object(fake_model, "save"):
                run_scenario(scenario, X_train, X_test, y_train, y_test,
                             {"filters": 16, "learning_rate": 0.001}, self._test_dir,
                             epochs=1, pca_components=0.95)

            self.assertNotIn("class_weight", fake_model.fit.call_args.kwargs)

    def test_tuning_does_not_pass_class_weights(self):
        fake_model = Mock()
        fake_model.predict.return_value = np.array([[0.1], [0.9]])
        fake_tf = SimpleNamespace(
            keras=SimpleNamespace(
                utils=SimpleNamespace(set_random_seed=Mock()),
                optimizers=SimpleNamespace(Adam=Mock(return_value=Mock())),
                metrics=SimpleNamespace(AUC=Mock(return_value=Mock())),
                callbacks=SimpleNamespace(EarlyStopping=Mock(return_value=Mock())),
            )
        )
        X = np.array([[0.0], [1.0]])
        y = pd.Series([0, 1])
        fake_model.fit.return_value = SimpleNamespace(history={})
        fake_model.predict.return_value = np.array([[0.1], [0.9]])
        with patch.dict("sys.modules", {"tensorflow": fake_tf}), \
             patch.object(pipeline, "build_cnn", return_value=fake_model):
            tune_cnn(X, y, X_val=X, y_val=y, epochs=1)
        self.assertNotIn("class_weight", fake_model.fit.call_args.kwargs)

    @property
    def _test_dir(self):
        import tempfile
        if not hasattr(self, "_temp_dir"):
            self._temp_dir = tempfile.TemporaryDirectory()
            self.addCleanup(self._temp_dir.cleanup)
        return self._temp_dir.name


if __name__ == "__main__":
    unittest.main()
