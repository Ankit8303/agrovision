import tempfile
import unittest
from pathlib import Path

import pandas as pd

from utils.crop_model import train_crop_recommendation_model


class CropModelTrainingTests(unittest.TestCase):
    def test_trained_model_predicts_from_the_seven_expected_features(self):
        rows = []
        for index in range(40):
            rows.append({
                "N": 20 + index,
                "P": 10 + index % 7,
                "K": 15 + index % 5,
                "temperature": 18 + (index % 10),
                "humidity": 40 + (index % 20),
                "ph": 5.0 + (index % 5) / 10,
                "rainfall": 80 + index * 2,
                "label": "crop_a" if index % 2 == 0 else "crop_b",
            })

        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "crop.csv"
            pd.DataFrame(rows).to_csv(dataset, index=False)

            model = train_crop_recommendation_model(dataset)
            prediction = model.predict(pd.DataFrame([rows[0]]).drop(columns=["label"]))

        self.assertEqual(prediction.shape, (1,))
        self.assertIn(prediction[0], {"crop_a", "crop_b"})
        self.assertEqual(
            list(model.feature_names_in_),
            ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"],
        )


if __name__ == "__main__":
    unittest.main()
