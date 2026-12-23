"""Optional physics tests, available after installing requirements.txt."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

READY = all(importlib.util.find_spec(m) is not None for m in ("numpy", "scipy"))
if READY:
    import numpy as np
    import fresh
    import reproduce


@unittest.skipUnless(
    READY, "Install the pinned NumPy and SciPy versions to run the physics tests"
)
class PhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.work.cleanup)
        cls.folder = Path(cls.work.name) / "wave"
        fresh.generate(cls.folder, 725193, 2)
        cls.truth = fresh.load(cls.folder / "private.npz")
        cls.ref = fresh.load(cls.folder / "reference.npz")

    def test_reference_replay(self):
        rerun = self.folder / "repeat.npz"
        fresh.predict(self.folder / "inputs.npz", rerun)
        v = fresh.load(rerun)
        np.testing.assert_allclose(v["field"], self.ref["field"])
        np.testing.assert_array_equal(v["sites"], self.ref["sites"])

    def test_visible_inputs(self):
        visible = fresh.load(self.folder / "inputs.npz")
        self.assertEqual(
            set(visible),
            {
                "pressure",
                "temperatures",
                "frequencies_hz",
                "source_positions",
                "query_positions",
                "microphones",
            },
        )
        self.assertEqual(visible["pressure"].shape, (48, 3, 9))
        self.assertEqual(visible["query_positions"].shape, (24, 3))
        self.assertFalse(
            {tuple(v) for v in visible["microphones"]}
            & {tuple(v) for v in visible["query_positions"]}
        )

    def test_correct_truth_and_unordered_pairs(self):
        sites = self.truth["sites"].copy()
        pairs = sites[:, 1] != -1
        sites[pairs] = sites[pairs, ::-1]
        counts, _, _ = fresh.scores(
            self.truth, dict(sites=sites, field=self.truth["field"])
        )
        self.assertEqual(counts["joint_passes"], 24)
        self.assertEqual(counts["false_additions"], 0)

    def test_abstentions_stay_in_denominator(self):
        rejected = dict(
            sites=np.full_like(self.ref["sites"], -1), field=self.ref["field"]
        )
        counts, _, _ = fresh.scores(self.truth, rejected)
        self.assertEqual(counts["weak_pairs"], 24)
        self.assertEqual(counts["deferred_pairs"], 24)
        self.assertEqual(counts["joint_passes"], 0)

    def test_reject_short_invalid_or_duplicate_output(self):
        for wrong in (
            self.ref["sites"][:-1],
            np.full_like(self.ref["sites"], 12),
            np.full_like(self.ref["sites"], 3),
        ):
            with self.assertRaises(ValueError):
                fresh.scores(self.truth, dict(sites=wrong, field=self.ref["field"]))

    def test_reject_published_seed(self):
        with self.assertRaises(ValueError):
            fresh.generate(self.folder / "forbidden", 612404, 2)

    def test_physics_reference(self):
        self.assertEqual(reproduce.regenerate(1)["decisions_checked"], 72)
        self.assertEqual(reproduce.scan()["outside"], 72)
