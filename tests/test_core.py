import io
import json
import sys
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = app.default_data()
        cls.bundle = app.build_bundle(cls.data)
        cls.reference = json.loads((ROOT / "tests/reference_report.json").read_text())

    def test_dataset_and_oof_match_the_uploaded_report(self):
        self.assertEqual(len(self.data), 19)
        self.assertEqual(self.data.Investasi.value_counts().to_dict(), {"Ya": 10, "Tidak": 9})
        np.testing.assert_array_equal(self.bundle["matrix"], self.reference["matrix"])
        np.testing.assert_allclose(self.bundle["metrics"]["Nilai"], self.reference["metrics"], atol=1e-12)
        for row, reference in zip(self.bundle["oof"].itertuples(index=False), self.reference["oof"]):
            self.assertEqual([str(row.No), str(row.Fold), row.Label_asli, row.Prediksi_OOF, row.Hasil], reference)
        self.assertEqual(self.bundle["folds"]["Jumlah_validasi"].tolist(), [4, 4, 4, 4, 3])
        self.assertEqual(self.bundle["folds"]["Benar"].tolist(), [1, 3, 2, 3, 1])

    def test_example_manual_and_sklearn_probabilities(self):
        result = app.predict_profile(self.bundle, app.EXAMPLE)
        self.assertEqual(result["prediction"], "Ya")
        self.assertAlmostEqual(result["probabilities"]["Ya"], self.reference["example_probability_ya"], places=12)
        raw = result["without_smoothing"]["summary"].set_index("Kelas")
        self.assertAlmostEqual(raw.loc["Ya", "Posterior"], 0.940992070809515, places=12)

    def test_all_combinations_and_original_labels_are_preserved(self):
        combinations = self.bundle["combinations"]
        self.assertEqual(len(combinations), 36)
        self.assertEqual(len(self.bundle["unknown"]), 17)
        self.assertEqual(self.bundle["unknown"]["Prediksi_Naive_Bayes"].value_counts().to_dict(), {"Ya": 13, "Tidak": 4})
        known = combinations[combinations.Investasi_Asli != "???"]
        self.assertTrue((known.Investasi_Asli == known.Investasi_Dilengkapi).all())
        for row, reference in zip(self.bundle["unknown"].to_dict("records"), self.reference["unknown"]):
            self.assertEqual(row["No"], int(reference[0]))
            self.assertEqual(row["Prediksi_Naive_Bayes"], reference[5])
            self.assertAlmostEqual(row["P_Ya"] * 100, float(reference[6].replace(",", ".")), delta=0.0051)
        for row in combinations.to_dict("records"):
            profile = {f: row[f] for f in app.FEATURES}
            result = app.predict_profile(self.bundle, profile)
            self.assertAlmostEqual(result["probabilities"]["Ya"], row["P_Ya"], places=12)

    def test_changed_data_changes_the_model(self):
        changed = self.data.copy()
        changed.loc[0, "Investasi"] = "Ya"
        bundle = app.build_bundle(changed)
        self.assertNotEqual(bundle["signature"], self.bundle["signature"])
        self.assertNotEqual(app.predict_profile(bundle, app.EXAMPLE)["probabilities"], app.predict_profile(self.bundle, app.EXAMPLE)["probabilities"])

    def test_zero_scores_without_smoothing_are_explicit(self):
        rows = [["Muda", "Lajang", "Tinggi", "Ya", label] for label in app.LABELS for _ in range(5)]
        frame = pd.DataFrame(rows, columns=app.FEATURES + [app.TARGET])
        bundle = app.build_bundle(frame)
        result = app.predict_profile(bundle, app.EXAMPLE)
        self.assertFalse(result["without_smoothing"]["defined"])
        self.assertTrue(result["manual"]["defined"])
        self.assertEqual(len(bundle["data"]), 10)
        self.assertEqual(len(bundle["unknown"]), 35)
        known = bundle["combinations"].loc[bundle["combinations"].Investasi_Asli != "???"].iloc[0]
        self.assertEqual(known["Investasi_Asli"], "Tidak / Ya")

    def test_csv_accepts_excel_separator_bom_and_spacing(self):
        frame = self.data.rename(columns={"Hutang_Konsumtif": "Hutang Konsumtif"}).copy()
        frame["Umur"] = "  " + frame["Umur"].str.lower() + "  "
        frame.insert(0, "No", range(1, 20))
        parsed = app.read_training_csv(frame.to_csv(index=False, sep=";").encode("utf-8-sig"))
        pd.testing.assert_frame_equal(parsed, self.data)

    def test_invalid_data_is_rejected_before_training(self):
        cases = []
        bad = self.data.copy(); bad.loc[0, "Umur"] = "Remaja"; cases.append(bad)
        bad = self.data.copy(); bad.loc[0, "Investasi"] = "???"; cases.append(bad)
        bad = self.data.copy(); bad.loc[0, "Status"] = None; cases.append(bad)
        cases.append(self.data.iloc[:7])
        cases.append(self.data.drop(columns="Penghasilan"))
        for frame in cases:
            with self.subTest(columns=list(frame.columns)):
                with self.assertRaises(app.DataError): app.validate_training_data(frame)
        with self.assertRaises(app.DataError): app.read_training_csv(b"")
        with self.assertRaises(app.DataError): app.read_training_csv(b"Umur,Umur\nMuda,Muda")
        with self.assertRaises(app.DataError): app.validate_profile({**app.EXAMPLE, "Umur": "Remaja"})

    def test_result_archive_contains_actual_data_and_reproducibility_metadata(self):
        prediction = app.predict_profile(self.bundle, app.EXAMPLE)
        content = app.result_archive(self.bundle, prediction, "Data laporan")
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            self.assertEqual(len(archive.namelist()), 17)
            metrics = pd.read_csv(archive.open("09_metrik_validasi_oof.csv"))
            np.testing.assert_allclose(metrics.Nilai, self.reference["metrics"])
            settings = json.loads(archive.read("16_konfigurasi.json"))
            self.assertEqual(settings["alpha"], 1)
            self.assertEqual(settings["random_state"], 42)
            self.assertEqual(settings["sha256_data"], self.bundle["signature"])
            self.assertTrue(archive.read("15_confusion_matrix.png").startswith(b"\x89PNG"))


if __name__ == "__main__":
    unittest.main()
