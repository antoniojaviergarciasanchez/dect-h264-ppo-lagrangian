"""Small CPU integration test that never overwrites training logs or weights."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys
import csv

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import train_budgeted as trainer
from evaluate_budgeted import evaluate_ppo_controller, evaluate_qarc, load_budgeted_ppo, load_budgeted_qarc
from evaluate_long_horizon import long_budgets
from train_shielded import load_config


class BudgetedTrainingTests(unittest.TestCase):
    def test_incomplete_batches_fail(self):
        for train in (trainer.train_budgeted_ppo, trainer.train_budgeted_qarc):
            for bad in (0, -1, 123):
                with self.assertRaises(ValueError):
                    train(101, interactions_override=bad)

    def test_policy_roundtrip(self):
        # Minimal models are only used to test the pipeline and discarded.
        with tempfile.TemporaryDirectory() as name, patch.object(trainer, "ROOT", Path(name)):
            for kind, n, train, load in (
                ("ppo", 1024, trainer.train_budgeted_ppo, load_budgeted_ppo),
                ("qarc", 160, trainer.train_budgeted_qarc, load_budgeted_qarc),
            ):
                p = train(101, interactions_override=n, training_route="train-stress",
                          output_tag="test_" + kind)
                state = torch.load(p, map_location="cpu", weights_only=True)
                self.assertEqual(state["configuration"]["interaction_budget"], n)
                model, seed, settings = load(p)
                self.assertEqual(seed, 101)
                self.assertEqual(settings["training_route"], "train-stress")
                args = (model, seed, 4101, "stress-range-sweep", 10, settings, long_budgets(10))
                if kind == "ppo":
                    rows, episode = evaluate_ppo_controller("full", *args,
                                                           settings["effective_planner_logit_weight"])
                    self.assertEqual(sum(p.numel() for k, p in model.named_parameters()
                                         if not k.startswith("critic.")), 209590)
                else:
                    rows, episode = evaluate_qarc(*args)
                self.assertEqual(len(rows), 10)
                self.assertTrue(np.isfinite(episode["mean_latency_ms"]))
                logfile = Path(name) / "results" / ("training_" + p.stem + ".csv")
                with logfile.open(newline="") as stream:
                    records = list(csv.DictReader(stream))
                self.assertEqual(len(records), 1)
                self.assertEqual(int(records[0]["interactions"]), n)
        self.assertEqual(load_config()["budgeted_dmprl"]["interaction_budget"], 327680)


if __name__ == "__main__":
    unittest.main()
