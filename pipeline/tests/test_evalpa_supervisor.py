"""V2.8 T2: supervisor survival-collapse watchdog (commit 29dd171, relative rule) on the real TYT log (fixture = results/tyt/runs/robust_d_v1/train/train_log.csv restricted to the columns anomaly() reads)
plus short-motion / high-term_frac behaviours.  CPU, no data besides the fixture."""
import csv
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pipeline")); sys.path.insert(0, str(REPO / "src"))
from pmpipe import supervisor as SV  # noqa: E402

LOG = REPO / "pipeline/tests/fixtures/evalpa/tyt_train_log_min.csv"


def rows_of(path=LOG):
    return list(csv.DictReader(open(path)))


def row(it, tf, **kw):
    r = dict(iteration=str(it), wm_loss="0.1", pi_loss="-9", v_loss="0.01", imag_rew="0.3", sim_rew="0.4", pi_gradnorm="3.0", term_frac=str(tf)); r.update({k: str(v) for k, v in kw.items()})
    return r


def synth(tfs, start=25, step=25):
    return [row(start + step * i, t) for i, t in enumerate(tfs)]


def replay(rows, fn):
    """the watchdog as supervisor.main uses it: after every new log row, anomaly(rows[-12:], it, hist=all rows so far)."""
    hits = []
    for i in range(len(rows)):
        hist = rows[:i + 1]; it = int(float(hist[-1]["iteration"]))
        r = fn(hist[-12:], it, hist)
        if r:
            hits.append((it, r))
    return hits


def old_absolute_rule(rows, it, hist=None):
    """the pre-29dd171 rule: it > 1500 and 8 consecutive rows term_frac > 0.6."""
    if it > 1500 and len(rows) >= 8 and all(float(r["term_frac"]) > 0.6 for r in rows[-8:]):
        return "survival collapse"
    return None


class TestTytReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = rows_of()

    def test_fixture(self):
        self.assertEqual(len(self.rows), 160); self.assertEqual(int(self.rows[-1]["iteration"]), 4000)
        tf = [float(r["term_frac"]) for r in self.rows if 3000 <= int(r["iteration"]) <= 4000]
        self.assertAlmostEqual(sum(tf) / len(tf), 0.747, delta=0.01)       # E report: it3000-4000 mean 0.747

    def test_new_rule_never_fires_on_the_tyt_log(self):
        self.assertEqual(replay(self.rows, SV.anomaly), [])

    def test_old_absolute_rule_would_have_fired_from_it1525(self):
        hits = replay(self.rows, old_absolute_rule)
        self.assertGreater(len(hits), 80); self.assertLessEqual(hits[0][0], 1650)   # E: 92 log points after it1525 (the log here starts after the rollbacks)

    def test_baseline_of_the_tyt_run(self):
        hist = [r for r in self.rows if int(r["iteration"]) <= 2000]
        self.assertAlmostEqual(SV.term_baseline(hist, 2000), 0.73, delta=0.03)      # E: term_baseline = 0.7297 at it4000 with the whole log


class TestShortAndHighTermFrac(unittest.TestCase):
    def test_flat_high_term_frac_from_the_start_is_not_a_collapse(self):
        r = synth([0.95] * 100)                                    # a run that is bad from the start: the gate's job, not the watchdog's (documented limitation)
        self.assertEqual(replay(r, SV.anomaly), [])

    def test_collapse_relative_to_own_baseline_fires(self):
        r = synth([0.30] * 80 + [0.70] * 20)                       # 0.30 -> 0.70 after it 2025: collapse
        hits = replay(r, SV.anomaly)
        self.assertTrue(hits and hits[0][0] > 2000 and "baseline" in hits[0][1])
        r2 = synth([0.72] * 80 + [0.90] * 20)                      # high baseline, +0.18: also a collapse
        self.assertTrue(replay(r2, SV.anomaly))

    def test_small_rise_on_a_high_baseline_does_not_fire(self):
        self.assertEqual(replay(synth([0.72] * 80 + [0.80] * 20), SV.anomaly), [])    # +0.08 < 0.15

    def test_no_history_falls_back_to_the_absolute_rule(self):
        rows = synth([0.7] * 12, start=1550)                        # resumed log that starts at it 1550: no baseline window -> conservative (old) behaviour
        self.assertIsNone(SV.term_baseline(rows, 1825))
        self.assertIn("survival collapse", SV.anomaly(rows[-12:], 1825, rows) or "")

    def test_short_motion_normal_training_window(self):
        """a 4.5 s motion trains with term_frac 0.63-0.75 for the whole run (TYT): the first 1500 iterations are exempt and later rows stay under baseline + 0.15."""
        tf = [0.63 + 0.0003 * i for i in range(160)]
        self.assertEqual(replay(synth(tf), SV.anomaly), [])

    def test_drift_detection_speed(self):
        """+0.30 over 750 iterations fires (at it 2225, +0.15 above the baseline); a drift of +0.2 spread over 6000 iterations is a KNOWN blind spot (the baseline is the median of the
        run's history up to 400 iterations ago and follows the drift): documented in research/v28/T2_eval/REPORT.md, not changed here."""
        fast = synth([0.55] * 70 + [0.55 + 0.01 * i for i in range(1, 31)])
        hits = replay(fast, SV.anomaly)
        self.assertTrue(hits and 2200 <= hits[0][0] <= 2300, hits[:1])
        slow = synth([0.55] * 70 + [0.55 + 0.2 * i / 240 for i in range(1, 241)])         # 240 rows x 25 it = 6000 it for +0.2
        self.assertEqual(replay(slow, SV.anomaly), [])

    def test_non_finite_and_explosion_still_detected(self):
        r = synth([0.3] * 20); r[-1]["wm_loss"] = "nan"
        self.assertIn("non-finite", SV.anomaly(r[-12:], 525, r))
        r = synth([0.3] * 20); r[-1]["v_loss"] = "99999"
        self.assertIn("explosion", SV.anomaly(r[-12:], 525, r))


if __name__ == "__main__":
    unittest.main()
