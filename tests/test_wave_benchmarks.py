"""Regression tests for archived counts and proposed scoring rules. No API calls."""

import contextlib
import csv
import io
import math
import tempfile
import unittest
from pathlib import Path

import verify
from score_designs import score


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = (
            (verify.ROOT / "outcomes.csv").read_text(encoding="utf-8").splitlines()
        )
        cls.example = next(
            r
            for r in csv.DictReader(cls.records)
            if r["policy"] == "adaptive" and r["profile"] == "0" and r["case"] == "15"
        )

    def test_expected_summary(self):
        report = io.StringIO()
        with contextlib.redirect_stdout(report):
            verify.run()
            verify.materials()
        expected = (verify.ROOT / "expected.txt").read_text(encoding="utf-8")
        self.assertEqual(report.getvalue(), expected)

    def corrupted(self, rows):
        with tempfile.TemporaryDirectory() as folder:
            csv_path = Path(folder) / "mutated.csv"
            csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                verify.run(csv_path)

    def test_reject_duplicate(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.corrupted(self.records + self.records[1:2])

    def test_reject_missing_row(self):
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.corrupted(self.records[:-1])

    def test_reject_nonfinite_score(self):
        rows = self.records.copy()
        words = rows[1].split(",")
        words[7] = "NaN"
        rows[1] = ",".join(words)
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            self.corrupted(rows)

    def test_reject_changed_decision(self):
        rows = self.records.copy()
        cols = rows[1].split(",")
        cols[7] = "9999"
        rows[1] = ",".join(cols)
        with self.assertRaisesRegex(ValueError, "reference mismatch"):
            self.corrupted(rows)

    def test_cutoff_tie_selects_single(self):
        e = self.example
        data = verify.describe(dict(e, score=e["cutoff"]))
        self.assertEqual(data[1], (4,))
        self.assertEqual(data[4], "second_missed")
        self.assertTrue(data[3])

    def test_map_at_limit_and_just_above(self):
        active = tuple(sorted(int(self.example[k]) for k in ("main", "weak")))
        e = dict(self.example, pair_id=verify.PAIRS.index(active), score=99)
        self.assertEqual(verify.describe(dict(e, nmse_pair_db=-10))[4], "joint_pass")
        self.assertEqual(
            verify.describe(dict(e, nmse_pair_db=-9.9999))[4], "map_only_failure"
        )

    def test_feedback_matches_archive(self):
        with (verify.ROOT / "feedback.csv").open(encoding="utf-8-sig", newline="") as f:
            feedback = list(csv.DictReader(f))
        self.assertEqual(len(feedback), 2)
        index = {
            (int(r["profile"]), int(r["case"])): r
            for r in csv.DictReader(self.records)
            if r["policy"] == "adaptive"
        }
        for r in feedback:
            p, c = r["case_id"].split("-")
            sites, found, err, passed, reason = verify.describe(
                index[int(p[1:]), int(c[1:])]
            )
            self.assertEqual(" and ".join(map(str, sites)), r["reference_sites"])
            self.assertEqual(" and ".join(map(str, found)), r["selected_sites"])
            self.assertAlmostEqual(err, float(r["field_error_dB"]), places=7)
            self.assertEqual(reason.replace("_", " "), r["failure_category"])
            self.assertTrue(passed)


class DesignRuleTests(unittest.TestCase):
    """Invented values here are test fixtures only. No generator has been evaluated."""

    targets = [dict(target_id=k, low_hz=100, high_hz=150) for k in ("alpha", "beta")]
    review = dict(
        target_id="alpha",
        slot=1,
        status="verified",
        low_hz=98,
        high_hz=153,
        min_reduction_db=10,
    )

    def test_pass_inclusive_and_count_absent(self):
        got = score(self.targets, [self.review])
        self.assertEqual(got["fraction_passing_within_five"], 0.5)
        self.assertEqual(got["unsolved_ids"], ["beta"])

    def test_no_candidate(self):
        self.assertEqual(score(self.targets, [])["targets_failed"], 2)

    def test_reject_unknown_duplicate_or_sixth_slot(self):
        for invalid in [
            self.review,
            dict(self.review, target_id="absent"),
            dict(self.review, slot=6),
            dict(self.review, slot=0),
        ]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                score(self.targets, [self.review, invalid])

    def test_worst_edge_or_attenuation_can_fail(self):
        for edit in (
            {"low_hz": 97.99},
            {"high_hz": 153.01},
            {"min_reduction_db": 9.999},
        ):
            self.assertEqual(
                score(self.targets, [dict(self.review, **edit)])["targets_passed"], 0
            )

    def test_do_not_double_count_targets(self):
        rows = [dict(self.review, slot=i) for i in range(1, 6)]
        self.assertEqual(score(self.targets, rows)["targets_passed"], 1)

    def test_invalid_candidate_still_consumes_slot(self):
        bad = [
            dict(target_id="beta", slot=i, status=status)
            for i, status in enumerate(("invalid", "solver_error", "timeout"), 1)
        ]
        got = score(self.targets, bad + [self.review])
        self.assertEqual(got["invalid_or_failed_slots"], 3)
        self.assertEqual(got["targets_failed"], 1)

    def test_deny_bad_measurements(self):
        for edit in (
            {"low_hz": math.inf},
            {"min_reduction_db": math.nan},
            {"high_hz": 80},
            {"low_hz": 0},
            {"status": "unknown"},
        ):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                score(self.targets, [dict(self.review, **edit)])


if __name__ == "__main__":
    unittest.main()
