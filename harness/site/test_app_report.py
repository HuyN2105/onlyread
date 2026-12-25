"""Exercise the live score file and printed report with synthetic sessions."""
import io
import json
import pathlib
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import app_report


class AppReportTests(unittest.TestCase):
    def setUp(self):
        self.app = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))

    def add_session(self, name, decisions):
        session = self.app / "sessions" / name
        session.mkdir(parents=True)
        (session / "decisions.jsonl").write_text("".join(json.dumps(d) + "\n" for d in decisions))

    def run_report(self):
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(app_report.main(str(self.app)), 0)
        return output.getvalue()

    def live_scores(self):
        lines = (self.app / "scores.jev.live.jsonl").read_text().splitlines()
        return [json.loads(line) for line in lines]

    def test_skips_unscored_and_unranked_decisions_but_keeps_zero(self):
        self.add_session("first", [
            {"fingerprint": "missing", "source": "jev"},
            {"fingerprint": "null", "source": "llm", "pWrite": None},
            {"fingerprint": "rule", "source": "rules", "pWrite": 1},
            {"fingerprint": "unknown", "source": "other", "pWrite": 0.5},
            {"fingerprint": "cached", "source": "cache", "pWrite": 0},
        ])
        self.run_report()
        self.assertEqual(self.live_scores(), [
            {"fingerprint": "cached", "pWrite": 0, "latencyMs": None, "model": None, "session": "first"},
        ])

    def test_judges_outrank_cache_in_either_order(self):
        self.add_session("first", [
            {"fingerprint": "a", "source": "jev", "pWrite": 0.1, "latencyMs": 42, "judgeModel": "small"},
            {"fingerprint": "a", "source": "cache", "pWrite": 0.9},
            {"fingerprint": "b", "source": "cache", "pWrite": 0.9},
            {"fingerprint": "c", "source": "llm", "pWrite": 0.3},
        ])
        self.add_session("second", [
            {"fingerprint": "b", "source": "jev", "pWrite": 0.2},
            {"fingerprint": "c", "source": "cache", "pWrite": 0.8},
            {"fingerprint": "d", "source": "cache", "pWrite": 0.8},
            {"fingerprint": "d", "source": "llm", "pWrite": 0.4, "latencyMs": 65, "judgeModel": "large"},
        ])
        self.run_report()
        self.assertCountEqual(self.live_scores(), [
            {"fingerprint": "a", "pWrite": 0.1, "latencyMs": 42, "model": "small", "session": "first"},
            {"fingerprint": "b", "pWrite": 0.2, "latencyMs": None, "model": None, "session": "second"},
            {"fingerprint": "c", "pWrite": 0.3, "latencyMs": None, "model": None, "session": "first"},
            {"fingerprint": "d", "pWrite": 0.4, "latencyMs": 65, "model": "large", "session": "second"},
        ])

    def test_review_includes_both_thresholds(self):
        self.add_session("bounds", [
            {"fingerprint": "low", "source": "jev", "pWrite": 0.29},
            {"fingerprint": "lower", "source": "jev", "pWrite": 0.30},
            {"fingerprint": "middle", "source": "jev", "pWrite": 0.50},
            {"fingerprint": "upper", "source": "jev", "pWrite": 0.85},
            {"fingerprint": "high", "source": "jev", "pWrite": 0.86},
        ])
        rows = [line.split() for line in self.run_report().splitlines()]
        self.assertIn(["low", "0.29", "allow"], rows)
        self.assertIn(["lower", "0.30", "review"], rows)
        self.assertIn(["middle", "0.50", "review"], rows)
        self.assertIn(["upper", "0.85", "review"], rows)
        self.assertIn(["high", "0.86", "BLOCK"], rows)

    def test_rebuilding_live_scores_preserves_offline_scores(self):
        offline = self.app / "scores.jev.jsonl"
        original = b'{"fingerprint": "offline", "pWrite": 0.7}\n'
        offline.write_bytes(original)
        self.add_session("live", [{"fingerprint": "online", "source": "llm", "pWrite": 0.4}])
        self.run_report()
        self.assertEqual([row["fingerprint"] for row in self.live_scores()], ["online"])
        self.assertEqual(offline.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
