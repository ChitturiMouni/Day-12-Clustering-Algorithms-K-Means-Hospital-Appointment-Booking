import unittest
import pandas as pd
from hospital_clustering.data import generate_sample_data, validate_data

class DataTests(unittest.TestCase):
    def test_generator_size(self):
        self.assertEqual(len(generate_sample_data(25)), 25)

    def test_too_small_generator(self):
        with self.assertRaises(ValueError):
            generate_sample_data(2)

    def test_missing_column(self):
        with self.assertRaises(ValueError):
            validate_data(pd.DataFrame({"patient_id": ["x"]}))

    def test_duplicate_ids(self):
        df = generate_sample_data(5)
        df.loc[1, "patient_id"] = df.loc[0, "patient_id"]
        with self.assertRaises(ValueError):
            validate_data(df)

    def test_missing_feature(self):
        df = generate_sample_data(5)
        df.loc[0, "no_show_rate"] = float("nan")
        with self.assertRaises(ValueError):
            validate_data(df)

    def test_rate_range(self):
        df = generate_sample_data(5)
        df.loc[0, "cancellation_rate"] = 1.2
        with self.assertRaises(ValueError):
            validate_data(df)

    def test_negative_value(self):
        df = generate_sample_data(5)
        df.loc[0, "avg_wait_minutes"] = -1
        with self.assertRaises(ValueError):
            validate_data(df)

if __name__ == "__main__":
    unittest.main()
