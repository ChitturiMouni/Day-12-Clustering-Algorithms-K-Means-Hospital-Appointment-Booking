import unittest
from hospital_clustering.data import generate_sample_data
from hospital_clustering.model import fit_best_model

class ModelTests(unittest.TestCase):
    def test_silhouette_selection(self):
        result, scores, best_k, scaler, model = fit_best_model(
            generate_sample_data(90), max_clusters=5
        )
        self.assertIn(best_k, scores)
        self.assertEqual(len(result), 90)
        self.assertIn("cluster", result.columns)
        self.assertGreaterEqual(len(set(result["cluster"])), 2)

    def test_invalid_max_clusters(self):
        with self.assertRaises(ValueError):
            fit_best_model(generate_sample_data(10), max_clusters=1)

    def test_identical_rows_rejected(self):
        df = generate_sample_data(6)
        for col in ["appointments", "avg_lead_days", "cancellation_rate",
                    "no_show_rate", "avg_wait_minutes"]:
            df[col] = 1
        with self.assertRaises(ValueError):
            fit_best_model(df)

if __name__ == "__main__":
    unittest.main()
