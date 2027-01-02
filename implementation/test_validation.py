import csv
from pathlib import Path
import tempfile
import unittest
from implementation import validation as v
from implementation.source_model import capture_times, fit, predict


class ValidationTests(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(v.reported(), (1765, 1800))
        for row in v.rows(v.HERE / "captures.csv"):
            self.assertEqual(len(capture_times(int(row["sensor_hz"]))), int(row["nominal_pictures"]))

    def test_calibration(self):
        sample = dict(capture="A", bitrate_kbps=180, gop_length=6, picture_position=1,
                      gop_order=3, encoded_bytes=1999)
        table = fit([sample]*5 + [dict(sample, gop_order=4, encoded_bytes=2001)]*4)
        self.assertEqual(predict(table,180,6,1,4,0),1999)
        self.assertEqual(predict(table,180,6,2,4,123),123)
        with self.assertRaises(ValueError):
            fit([dict(sample, capture="D")])

    def test_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("runs", "actions"):
                with (folder / (name+".csv")).open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["capture","initial_gop","training_seed"] +
                        (["received_kbps","mean_recovery_ms"] if name=="runs" else ["epoch","action_index"]))
                    for k in sorted(v.KEYS):
                        if name == "runs":
                            writer.writerow([*k, 10, 100])
                        else:
                            for t in range(60):
                                writer.writerow([*k, t, 0])
            self.assertEqual(len(v.load_branch(folder)[1]),1800)
            with (folder / "actions.csv").open("a") as f:
                f.write("D,3,101,0,1\n")
            with self.assertRaises(ValueError):
                v.load_branch(folder)
