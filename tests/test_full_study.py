import unittest
from peftlab.full_study import (
    class_weights, classification_metrics, evidence_metrics,
    commands, parser, aggregate, summary_row, verify_result, verify_protocol,
)


class FullStudyTests(unittest.TestCase):
    def test_inverse_frequency(self):
        labels = [0, 0, 1, 1, 1] + [2] * 7
        weights = class_weights(labels)
        self.assertGreater(weights[0], weights[1])
        self.assertGreater(weights[1], weights[2])
        self.assertAlmostEqual(sum(weights[i] * labels.count(i) for i in range(3)), 12)
        with self.assertRaises(ValueError):
            class_weights([0, 1])

    def test_detect_majority_collapse(self):
        y = [0, 1] + [2] * 8
        m = classification_metrics(y, [2] * 10)
        self.assertAlmostEqual(m["accuracy"], .8)
        self.assertAlmostEqual(m["balanced_accuracy"], 1/3)
        self.assertEqual(m["minority_macro_f1"], 0)
        self.assertTrue(m["collapsed"])
        self.assertEqual(m["confusion_matrix"], [[0,0,1],[0,0,1],[0,0,8]])

    def test_pilot_exclusion(self):
        records = [{"id": str(i), "true": i % 3, "pred": i % 3} for i in range(9)]
        records[0]["pred"] = 2
        m = evidence_metrics(records, {"0"})
        self.assertEqual(m["n"], 8)
        self.assertEqual(m["macro_f1"], 1)

    def test_full_data_and_weights(self):
        args = parser().parse_args(["--output", "runs/test", "--include-full"])
        v = list(commands(args, 42))
        self.assertEqual(len(v), 6)
        for name, method, weighted, cmd in v:
            self.assertEqual(cmd[cmd.index("--train-limit")+1], "0")
            self.assertEqual(cmd[cmd.index("--eval-limit")+1], "0")
            self.assertEqual("--class-weighted" in cmd, weighted)
            self.assertEqual("--save-model" in cmd, method != "baseline")

    def test_protocol_validation(self):
        ref = {k: "same" for k in ("model","model_revision","data","protocol",
                                    "device","dtype","hardware","versions")}
        verify_protocol(ref, {**ref, "method": "qlora"})
        with self.assertRaises(ValueError):
            verify_protocol(ref, {**ref, "dtype": "changed"})

    def test_reject_missing_gpu_and_duplicate_predictions(self):
        stats = {"train": 3}
        ev = [{"id": str(i), "label": i} for i in range(3)]
        evidence = [{"id": str(i), "true": i, "pred": i,
                     "probabilities": [float(j == i) for j in range(3)]} for i in range(3)]
        result = {"status": "completed", "method": "baseline", "class_weighted": False,
                  "data": stats, "device": "cuda:0", "protocol": {"seed": 42},
                  "predictions": evidence, "hardware": {"gpu": "GPU"},
                  "gpu_peak_allocated_mib": {"evaluation": 10, "train": None}}
        verify_result(result, "baseline", False, stats, ev, "cuda:0", 42)
        with self.assertRaises(ValueError):
            verify_result({**result, "predictions": evidence[:2] + evidence[:1]},
                          "baseline", False, stats, ev, "cuda:0", 42)
        with self.assertRaises(ValueError):
            verify_result({**result, "hardware": {"gpu": None}},
                          "baseline", False, stats, ev, "cuda:0", 42)

    def test_aggregate_no_fake_variance(self):
        m = classification_metrics([0,1,2], [0,1,2])
        rows = [summary_row(42, "majority", m)]
        out = aggregate(rows)[0]
        self.assertIsNone(out["macro_f1_sample_sd"])
        self.assertIsNone(out["gpu_train_peak_allocated_mib_mean"])
        self.assertEqual(out["macro_f1_mean"], 1)


if __name__ == "__main__":
    unittest.main()
