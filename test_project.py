"""Run after training. Only load trusted, locally generated artifacts."""
import json
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.sparse import hstack
from sklearn.metrics import confusion_matrix

from features import CATS, features, load, split
from models import ClickNet, predict
from rules import score


class Checks(unittest.TestCase):
    def test_history(self):
        df = load()
        a, b = split(df)
        for i in a, b:
            self.assertLess(df.click_time.iloc[i-1], df.click_time.iloc[i])
        pd.testing.assert_frame_equal(features(df.iloc[:500]), features(df).iloc[:500])
        self.assertEqual(len(df), 100000)
        self.assertEqual(df.is_attributed.sum(), 227)

    def test_rules(self):
        rows = [(i, 1, i) for i in range(6)] + [(6, 2, 5), (7, 1, 30)]
        self.assertEqual([v for _, v in score(rows)], [0, 0, 0, 0, 1, 2, 0, 0])

    def test_reload(self):
        torch.set_num_threads(2)
        df = load()
        _, b = split(df)
        encoder, scaler, lr = joblib.load("pipeline.joblib")
        x = scaler.transform(features(df).iloc[b:])
        cats = df.iloc[b:][CATS]
        sparse = hstack([encoder.transform(cats), x], format="csr")
        ids = np.column_stack([pd.Categorical(cats[k], categories=c).codes.astype("int64")+1
                               for k, c in zip(CATS, encoder.categories_)])
        saved = torch.load("network.pt", map_location="cpu", weights_only=True)
        net = ClickNet(saved["sizes"], saved["width"])
        net.load_state_dict(saved["state"])
        results = json.loads(Path("metrics.json").read_text())
        for name, scores in [("Logistic", lr.predict_proba(sparse)[:, 1]),
                             ("Embedding", predict(net.eval(), torch.from_numpy(ids),
                                                   torch.from_numpy(x)))]:
            binary = scores >= results[name]["threshold"]
            matrix = confusion_matrix(df.is_attributed.iloc[b:], binary)
            self.assertEqual(matrix.tolist(), results[name]["confusion"])


if __name__ == "__main__":
    unittest.main()
