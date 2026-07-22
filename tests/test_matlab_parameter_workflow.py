from __future__ import annotations

import os
import sys
import unittest
import inspect
from types import SimpleNamespace

import numpy as np


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
NEW_CODE_DIR = os.path.join(ROOT, "new", "code")

if NEW_CODE_DIR in sys.path:
    sys.path.remove(NEW_CODE_DIR)
sys.path.insert(0, NEW_CODE_DIR)

from EMclusterN import EMclusterN
from cpbic_analysis import cpbic_analysis
import analysis_params
import BICtestN
import findcp


class MatlabEMParameterTest(unittest.TestCase):
    def test_algorithm_parameters_are_loaded_from_text_file(self):
        values = analysis_params.load_parameters()

        self.assertEqual(findcp.CHANGE_POINT_ALPHA, float(values["CHANGE_POINT_ALPHA"]))
        self.assertEqual(findcp.CHANGE_POINT_MIN_SPACING, int(values["CHANGE_POINT_MIN_SPACING"]))
        self.assertEqual(BICtestN.MAX_STATES_TO_TEST, int(values["MAX_STATES_TO_TEST"]))

    def test_removed_old_noise_arguments_from_new_signatures(self):
        em_params = inspect.signature(EMclusterN).parameters
        cpbic_params = inspect.signature(cpbic_analysis).parameters

        for name in ("noise_scale", "sigma_floor"):
            self.assertNotIn(name, em_params)
            self.assertNotIn(name, cpbic_params)

    def test_one_state_mean_is_duration_weighted(self):
        yi = [
            SimpleNamespace(tr=np.array([1.0, 2.0, 3.0]), t=3, intensity=2.0, group=[1, 1]),
            SimpleNamespace(tr=np.array([7.0, 9.0]), t=2, intensity=8.0, group=[1, 2]),
        ]

        yem = EMclusterN(yi)
        entries = yem[0]

        expected_mu = 22.0 / 5.0
        expected_sigma = np.sqrt(4.0 / 5.0)

        self.assertEqual(len(entries), 2)
        for entry in entries:
            self.assertEqual(entry.state, 1)
            self.assertEqual(entry.nos, 1)
            self.assertAlmostEqual(entry.intensity, expected_mu)
            self.assertAlmostEqual(entry.sigma, expected_sigma)
            self.assertAlmostEqual(entry.pk, 1.0)
            self.assertGreater(entry.prob, 0.0)

    def test_cpbic_pipeline_runs_with_matlab_style_parameters(self):
        rng = np.random.default_rng(123)
        trace = np.r_[
            rng.normal(100, 3, 40),
            rng.normal(180, 4, 45),
            rng.normal(100, 3, 35),
            rng.normal(240, 5, 50),
        ]

        ns, state_parameters, change_points, _yem, ng_best, yi_struct = cpbic_analysis(trace, use_em=True)

        self.assertGreaterEqual(ns, 1)
        self.assertGreaterEqual(ng_best, 1)
        self.assertEqual(change_points, [39, 84, 119])
        self.assertEqual(len(yi_struct), 4)
        self.assertEqual(state_parameters.shape, (ns, 3))


if __name__ == "__main__":
    unittest.main()
