import json
from pathlib import Path
import unittest

import predict as model


class TestAnalysis(unittest.TestCase):
    def setUp(self):
        self.sample = json.loads(Path(__file__).with_name('example.json').read_text(encoding="utf-8"))

    def test_holdout(self):
        r=model.analyze(self.sample)
        self.assertEqual(r["testing"],200)
        self.assertEqual(len(r["models"]),4)
        for report in r["models"].values():
            self.assertEqual(sum(map(sum, report["confusion"])),200)

    def test_label_not_in_features(self):
        r=next(model.simulate(1,10))
        self.assertEqual(model.features(r),model.features(dict(r,stop=1-r["stop"])))

    def test_reject_one_class(self):
        rows=[dict(r,stop=0) for r in model.simulate(90,2)]
        with self.assertRaises(ValueError):
            model.analyze(dict(seed=4,trips=rows))


if __name__ == "__main__":
    unittest.main()
