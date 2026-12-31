"""Run with: python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from analysis import node_failure_stats


class NodeFailureStats(unittest.TestCase):
    def test_multi_node_job_counts_once_on_each_node(self):
        jobs = pd.DataFrame({
            "id_job": [1, 2],
            "state_name": ["FAILED", "COMPLETED"],
            "id_user": [10, 11],
            "exit_status": [1, 0],
            "time_end": [100, 200],
        })
        # Job 1 spans both nodes and has two GPUs on node a.
        gpus = pd.DataFrame({"id_job": [1, 1, 1, 2], "Node": ["a", "a", "b", "b"]})

        stats, _ = node_failure_stats(jobs, gpus)
        stats = stats.set_index("Node")

        self.assertEqual(stats["n_jobs"].to_dict(), {"a": 1, "b": 2})
        self.assertEqual(stats["n_failed"].to_dict(), {"a": 1, "b": 1})


if __name__ == "__main__":
    unittest.main()
