import sys
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app


def button(at, label):
    return next(item for item in at.button if item.label == label)


class InterfaceTests(unittest.TestCase):
    def new_app(self):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(at.exception, [e.message for e in at.exception])
        return at

    def test_all_six_pages_render(self):
        at = self.new_app()
        for page in app.PAGES:
            with self.subTest(page=page):
                at.sidebar.radio[0].set_value(page).run()
                self.assertFalse(at.exception, [e.message for e in at.exception])
                self.assertFalse(at.error, [e.value for e in at.error])

    def test_navigation_and_prediction_form_change_the_visible_result(self):
        at = self.new_app()
        button(at, "Coba prediksi").click().run()
        self.assertEqual(at.sidebar.radio[0].value, "Prediksi & Perhitungan")
        for feature, value in dict(zip(app.FEATURES, ["Muda", "Lajang", "Tinggi", "Ya"])).items():
            next(item for item in at.selectbox if item.key == "input_" + feature).select(value)
        button(at, "Hitung prediksi").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["profile"]["Umur"], "Muda")
        self.assertTrue(any(item.value == "Hasil prediksi: Tidak" for item in at.subheader))

    def test_missing_csv_has_a_clear_message_and_keeps_the_active_model(self):
        at = self.new_app()
        signature = at.session_state["bundle"]["signature"]
        at.sidebar.radio[0].set_value("Data & Model").run()
        next(r for r in at.radio if r.key == "source_choice").set_value("Unggah CSV").run()
        button(at, "Bangun model & evaluasi").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Pilih berkas CSV" in item.value for item in at.error))
        self.assertEqual(at.session_state["bundle"]["signature"], signature)

    def test_rebuild_default_model_and_filter_errors(self):
        at = self.new_app()
        at.sidebar.radio[0].set_value("Data & Model").run()
        button(at, "Bangun model & evaluasi").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.success)
        at.sidebar.radio[0].set_value("Evaluasi Model").run()
        next(w for w in at.checkbox if w.key == "only_errors").check().run()
        frames = [element.value for element in at.dataframe if "Prediksi_OOF" in element.value.columns]
        self.assertEqual(len(frames), 1)
        self.assertEqual(len(frames[0]), 9)
        self.assertTrue((frames[0].Hasil == "Salah").all())

    def test_editing_labels_rebuilds_the_active_model(self):
        at = self.new_app()
        original = at.session_state["bundle"]["signature"]
        at.sidebar.radio[0].set_value("Data & Model").run()
        next(r for r in at.radio if r.key == "source_choice").set_value("Edit tabel").run()
        at.session_state["training_editor_" + original] = {
            "edited_rows": {0: {"Investasi": "Ya"}}, "added_rows": [], "deleted_rows": [],
        }
        button(at, "Bangun model & evaluasi").click().run()
        self.assertFalse(at.exception)
        self.assertFalse(at.error)
        self.assertEqual(at.session_state["bundle"]["data"].iloc[0]["Investasi"], "Ya")
        self.assertNotEqual(at.session_state["bundle"]["signature"], original)
        self.assertEqual(at.session_state["source_name"], "Tabel yang diedit pada sesi ini")

    def test_invalid_table_edits_keep_the_previous_model(self):
        at = self.new_app()
        original = at.session_state["bundle"]["signature"]
        at.sidebar.radio[0].set_value("Data & Model").run()
        next(r for r in at.radio if r.key == "source_choice").set_value("Edit tabel").run()
        at.session_state["training_editor_" + original] = {
            "edited_rows": {}, "added_rows": [], "deleted_rows": list(range(15)),
        }
        button(at, "Bangun model & evaluasi").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.error)
        self.assertEqual(at.session_state["bundle"]["signature"], original)


if __name__ == "__main__":
    unittest.main()
