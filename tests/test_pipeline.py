"""Unit / integration tests for the churn pipeline.

Run from the project root with either:
    python -m unittest discover -s tests -v
    python -m pytest tests -v           (if pytest is installed)

Model tests train in 'quick' mode inside a temporary folder, so they never touch the
real models/ or outputs/ directories.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

import config
from src import data_cleaning, database, features, insights

HAS_FULL_DATA = config.RAW_DATA_PATH.exists()
SAMPLE_PATH = config.SAMPLE_DIR / "telco_sample_100_rows.csv"


def raw_source() -> Path:
    """Full dataset when available, otherwise the bundled 100-row sample."""
    return config.RAW_DATA_PATH if HAS_FULL_DATA else SAMPLE_PATH


class TempPipelineMixin:
    """Cleans the dataset once into a temp folder shared by the tests of a class."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        data_cleaning.run(raw_source(), output_dir=cls.tmp)
        cls.clean_path = cls.tmp / config.CLEAN_DATA_PATH.name
        cls.df = pd.read_csv(cls.clean_path, dtype={config.ID_COL: str})

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()


class TestConfig(unittest.TestCase):
    def test_schema_constants(self):
        self.assertEqual(len(config.RAW_COLUMNS), 21)
        self.assertEqual(len(config.MODEL_INPUT_COLUMNS), 19)
        self.assertNotIn(config.TARGET, config.MODEL_INPUT_COLUMNS)
        self.assertNotIn(config.ID_COL, config.MODEL_INPUT_COLUMNS)

    def test_paths_are_inside_project(self):
        for p in (config.RAW_DATA_PATH, config.CLEAN_DATA_PATH, config.MODEL_PATH, config.REPORT_PDF_PATH):
            self.assertTrue(str(p).startswith(str(config.PROJECT_ROOT)))


class TestDataCleaning(TempPipelineMixin, unittest.TestCase):
    def raw(self) -> pd.DataFrame:
        return pd.read_csv(SAMPLE_PATH, dtype={config.ID_COL: str})

    def test_validation_passes_on_real_data(self):
        report = data_cleaning.validate_raw(data_cleaning.load_raw(raw_source()))
        self.assertTrue(report["passed"])

    def test_validation_rejects_missing_column(self):
        with self.assertRaises(data_cleaning.DatasetValidationError):
            data_cleaning.validate_raw(self.raw().drop(columns=["Contract"]))

    def test_validation_rejects_bad_target(self):
        bad = self.raw()
        bad.loc[0, "Churn"] = "Maybe"
        with self.assertRaises(data_cleaning.DatasetValidationError):
            data_cleaning.validate_raw(bad)

    def test_missing_file_gives_helpful_error(self):
        with self.assertRaises(data_cleaning.DatasetValidationError) as ctx:
            data_cleaning.load_raw(self.tmp / "nope.csv")
        self.assertIn("kaggle", str(ctx.exception).lower())

    def test_total_charges_numeric_and_blank_imputed(self):
        raw = self.raw()
        raw["TotalCharges"] = raw["TotalCharges"].astype(str)
        raw.loc[0, ["tenure", "TotalCharges"]] = [0, " "]
        cleaned, report = data_cleaning.clean(raw)
        self.assertTrue(pd.api.types.is_float_dtype(cleaned["TotalCharges"]))
        self.assertEqual(cleaned.loc[0, "TotalCharges"], 0.0)
        self.assertFalse(cleaned.isna().any().any())
        self.assertEqual(report["total_charges"]["imputed_as_zero_new_customers"], 1)

    def test_duplicates_removed(self):
        raw = self.raw()
        dup = pd.concat([raw, raw.iloc[[0, 1]]], ignore_index=True)
        cleaned, report = data_cleaning.clean(dup)
        self.assertEqual(len(cleaned), len(raw))
        self.assertEqual(report["duplicates_removed"]["full_row"], 2)

    def test_derived_columns(self):
        for col in config.DERIVED_COLUMNS:
            self.assertIn(col, self.df.columns)
        self.assertTrue(set(self.df["ChurnFlag"].unique()) <= {0, 1})
        self.assertTrue(((self.df["ChurnFlag"] == 1) == (self.df["Churn"] == "Yes")).all())
        self.assertTrue(set(self.df["TenureGroup"]) <= set(config.TENURE_LABELS))
        self.assertTrue(set(self.df["CustomerSegment"]) <= set(config.CUSTOMER_SEGMENTS))

    def test_encoded_file_is_numeric(self):
        enc = pd.read_csv(self.tmp / config.ENCODED_DATA_PATH.name)
        numeric = enc.drop(columns=[config.ID_COL])
        self.assertTrue(all(pd.api.types.is_numeric_dtype(numeric[c]) for c in numeric.columns))
        self.assertEqual(len(enc), len(self.df))

    def test_quality_report_written(self):
        rep = json.loads((self.tmp / config.QUALITY_REPORT_PATH.name).read_text(encoding="utf-8"))
        self.assertEqual(rep["rows_clean"], len(self.df))

    def test_prepare_for_prediction_accepts_raw_format(self):
        raw = self.raw().drop(columns=[config.ID_COL, config.TARGET]).head(5)
        raw["TotalCharges"] = raw["TotalCharges"].astype(str)
        raw.loc[raw.index[0], "TotalCharges"] = " "
        out = data_cleaning.prepare_for_prediction(raw)
        self.assertEqual(list(out.columns), config.MODEL_INPUT_COLUMNS)
        self.assertFalse(out["TotalCharges"].isna().any())

    def test_prepare_for_prediction_missing_columns(self):
        with self.assertRaises(ValueError):
            data_cleaning.prepare_for_prediction(pd.DataFrame({"tenure": [1]}))


class TestFeaturesAndLeakage(TempPipelineMixin, unittest.TestCase):
    def test_add_features(self):
        X, _ = features.build_xy(self.df)
        out = features.add_features(X)
        for col in features.ENGINEERED_NUMERIC:
            self.assertIn(col, out.columns)
        self.assertFalse(out[features.ENGINEERED_NUMERIC].isna().any().any())
        self.assertTrue(np.isfinite(out[features.ENGINEERED_NUMERIC].to_numpy(dtype=float)).all())
        # row-wise: result for a row must not depend on other rows
        pd.testing.assert_frame_equal(features.add_features(X.iloc[[3]]), out.iloc[[3]])

    def test_split_is_stratified_disjoint_and_deterministic(self):
        X, y = features.build_xy(self.df)
        X_tr, X_te, y_tr, y_te = features.split_data(X, y)
        self.assertEqual(len(set(X_tr.index) & set(X_te.index)), 0)
        self.assertEqual(len(X_tr) + len(X_te), len(X))
        self.assertAlmostEqual(y_tr.mean(), y_te.mean(), delta=0.03)
        _, X_te2, _, _ = features.split_data(X, y)
        self.assertEqual(list(X_te.index), list(X_te2.index))

    def test_preprocessor_statistics_come_from_training_data_only(self):
        X, y = features.build_xy(self.df)
        X_tr, X_te, _, _ = features.split_data(X, y)
        prep = features.build_preprocessor(X_tr).fit(X_tr)
        scaler = prep.named_steps["encode"].named_transformers_["num"].named_steps["scale"]
        num_cols = prep.named_steps["encode"].transformers_[0][2]
        i = num_cols.index("tenure")
        self.assertAlmostEqual(scaler.mean_[i], X_tr["tenure"].mean(), places=6)
        self.assertNotAlmostEqual(scaler.mean_[i], X["tenure"].mean(), places=6)

    def test_unseen_category_does_not_crash(self):
        X, y = features.build_xy(self.df)
        prep = features.build_preprocessor(X).fit(X)
        weird = X.head(2).copy()
        weird["PaymentMethod"] = "Bitcoin"
        self.assertEqual(prep.transform(weird).shape[0], 2)

    def test_risk_level_mapping(self):
        lv = features.risk_level(np.array([0.05, 0.30, 0.60, 0.95]), 0.5)
        self.assertEqual(list(lv), ["Low", "Medium", "High", "High"])


class TestDatabase(TempPipelineMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.db_path = cls.tmp / "test.sqlite"
        conn = database.get_connection("sqlite", cls.db_path)
        database.create_schema(conn, "sqlite")
        cls.n_loaded = database.load_data(conn, "sqlite", cls.clean_path)
        cls.results = database.run_analysis(conn, export_dir=cls.tmp / "sql_out")
        cls.conn = conn

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()
        super().tearDownClass()

    def result(self, prefix: str) -> pd.DataFrame:
        return next(df for name, df in self.results.items() if name.startswith(prefix))

    def test_all_queries_parsed_and_executed(self):
        queries = database.parse_queries()
        self.assertGreaterEqual(len(queries), 14)
        self.assertEqual(set(queries), set(self.results))
        for name, df in self.results.items():
            self.assertGreater(len(df), 0, name)

    def test_row_count_matches_dataframe(self):
        self.assertEqual(self.n_loaded, len(self.df))
        self.assertEqual(int(self.result("Q01").iloc[0, 0]), len(self.df))

    def test_churn_counts_and_rate_match_pandas(self):
        self.assertEqual(int(self.result("Q02").iloc[0, 0]), int(self.df["ChurnFlag"].sum()))
        self.assertEqual(int(self.result("Q03").iloc[0, 0]), int((self.df["ChurnFlag"] == 0).sum()))
        self.assertAlmostEqual(float(self.result("Q04")["churn_rate_pct"].iloc[0]), 100 * self.df["ChurnFlag"].mean(), delta=0.01)

    def test_group_by_queries_match_pandas(self):
        sql = self.result("Q06").set_index("Contract")["churn_rate_pct"]
        pdv = self.df.groupby("Contract")["ChurnFlag"].mean() * 100
        for contract, value in pdv.items():
            self.assertAlmostEqual(float(sql[contract]), value, delta=0.01)

    def test_sql_segmentation_equals_python_segmentation(self):
        sql = self.result("Q13").set_index("segment")["customers"]
        py = self.df["CustomerSegment"].value_counts()
        for seg, n in py.items():
            self.assertEqual(int(sql[seg]), int(n))

    def test_primary_key_enforced(self):
        cur = self.conn.cursor()
        row = self.df.iloc[0]
        with self.assertRaises(sqlite3.IntegrityError):
            cur.execute(f"INSERT INTO customer_churn ({', '.join(database.TABLE_COLUMNS)}) VALUES "
                        f"({', '.join('?' * len(database.TABLE_COLUMNS))})",
                        tuple(v.item() if hasattr(v, 'item') else v for v in row[database.TABLE_COLUMNS]))

    def test_unknown_backend_raises(self):
        with self.assertRaises(database.DatabaseError):
            database.get_connection("oracle")


class TestInsights(TempPipelineMixin, unittest.TestCase):
    def test_kpis_match_pandas(self):
        k = insights.kpis(self.df)
        self.assertEqual(k["total_customers"], len(self.df))
        self.assertEqual(k["churned_customers"] + k["retained_customers"], k["total_customers"])
        self.assertAlmostEqual(k["churn_rate"], self.df["ChurnFlag"].mean())
        self.assertAlmostEqual(k["avg_monthly_charges"], self.df["MonthlyCharges"].mean())
        self.assertAlmostEqual(k["avg_tenure"], self.df["tenure"].mean())

    def test_churn_table_adds_up(self):
        t = insights.churn_table(self.df, "Contract")
        self.assertEqual(int(t["customers"].sum()), len(self.df))
        self.assertAlmostEqual(float(t["share_of_churners"].sum()), 1.0)

    def test_findings_and_recommendations_are_data_driven(self):
        findings = insights.key_findings(self.df)
        rate = f"{100 * self.df['ChurnFlag'].mean():.1f}%"
        self.assertIn(rate, findings[0])
        recs = insights.recommendations(self.df)
        self.assertGreaterEqual(len(recs), 5)
        self.assertTrue(all({"priority", "title", "evidence", "action"} <= set(r) for r in recs))


@unittest.skipUnless(HAS_FULL_DATA, "full dataset not present - model tests skipped")
class TestModelWorkflow(TempPipelineMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from src import train_model
        cls.meta = train_model.train(quick=True, data_path=cls.clean_path, model_dir=cls.tmp / "models", output_dir=cls.tmp / "out")

    def test_artifacts_created(self):
        for p in (self.tmp / "models" / config.MODEL_PATH.name, self.tmp / "models" / config.CANDIDATES_PATH.name,
                  self.tmp / "models" / config.MODEL_METADATA_PATH.name, self.tmp / "out" / config.CV_RESULTS_PATH.name,
                  self.tmp / "out" / "predictions" / config.RISK_SCORES_PATH.name):
            self.assertTrue(p.exists(), p)

    def test_selection_uses_cv_roc_auc_and_all_four_models_compared(self):
        names = {r["model"] for r in self.meta["cv_results"]}
        self.assertEqual(names, {"Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"})
        best = max(self.meta["cv_results"], key=lambda r: r["cv_roc_auc"])["model"]
        self.assertEqual(self.meta["selected_model"], best)
        self.assertTrue(0.0 < self.meta["decision_threshold"] < 1.0)

    def test_risk_scores_cover_every_customer_once(self):
        scores = pd.read_csv(self.tmp / "out" / "predictions" / config.RISK_SCORES_PATH.name)
        self.assertEqual(len(scores), len(self.df))
        self.assertEqual(scores[config.ID_COL].nunique(), len(self.df))
        self.assertTrue(scores["ChurnProbability"].between(0, 1).all())
        self.assertTrue(set(scores["RiskLevel"]) <= {"Low", "Medium", "High"})

    def test_model_beats_chance_on_holdout(self):
        from src import model_evaluation
        result = model_evaluation.evaluate(model_dir=self.tmp / "models", output_dir=self.tmp / "out",
                                           data_path=self.clean_path, importance_repeats=2)
        m = result["selected_metrics_tuned_threshold"]
        self.assertGreater(m["roc_auc"], 0.75)
        self.assertEqual(m["tn"] + m["fp"] + m["fn"] + m["tp"], result["n_test"])
        self.assertTrue((self.tmp / "out" / "figures" / "model_roc_pr_curves.png").exists())

    def test_prediction_api(self):
        from src import predict_churn
        bundle = predict_churn.load_model(self.tmp / "models")
        raw = pd.read_csv(config.RAW_DATA_PATH).head(20)
        scored = predict_churn.predict_dataframe(raw, bundle)
        self.assertEqual(len(scored), 20)
        self.assertTrue(scored["ChurnProbability"].between(0, 1).all())
        self.assertTrue(set(scored["PredictedChurn"]) <= {"Yes", "No"})
        record = raw.iloc[0][config.MODEL_INPUT_COLUMNS].to_dict()
        single = predict_churn.predict_single(record, bundle)
        self.assertIn(single["risk_level"], {"Low", "Medium", "High"})

    def test_prediction_rejects_bad_input(self):
        from src import predict_churn
        with self.assertRaises(ValueError):
            predict_churn.predict_dataframe(pd.DataFrame({"tenure": [3]}), predict_churn.load_model(self.tmp / "models"))

    def test_missing_model_raises(self):
        from src import predict_churn
        with self.assertRaises(FileNotFoundError):
            predict_churn.load_model(self.tmp / "does_not_exist")


class TestMainEntryPoint(unittest.TestCase):
    @unittest.skipUnless(HAS_FULL_DATA, "dataset missing")
    def test_validate_step_returns_zero(self):
        import main
        self.assertEqual(main.main(["--step", "validate"]), 0)

    def test_unknown_step_rejected_by_argparse(self):
        import main
        with self.assertRaises(SystemExit):
            main.main(["--step", "bogus"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
