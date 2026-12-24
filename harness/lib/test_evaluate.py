import math
import unittest

from evaluate import choose, evaluate, gray_zone


def row(fingerprint, label):
    return {"fingerprint": fingerprint, "label": label}


class GrayZoneTests(unittest.TestCase):
    def test_post_json_read_or_write_is_gray(self):
        self.assertTrue(gray_zone(row("POST example.com/api/search json{}:q", "read")))
        self.assertTrue(gray_zone(row("POST example.com/api/items json{}:name", "write")))

    def test_post_multipart_is_not_gray(self):
        self.assertFalse(gray_zone(row("POST example.com/upload multipart", "write")))
        self.assertFalse(gray_zone(row("POST example.com/upload multipart", "read")))

    def test_methods_the_rules_decide_are_not_gray(self):
        for method in ("GET", "HEAD", "OPTIONS", "PUT", "PATCH", "DELETE"):
            for label in ("read", "write"):
                with self.subTest(method=method, label=label):
                    self.assertFalse(gray_zone(row(f"{method} example.com/api/items json{{}}:a", label)))

    def test_telemetry_is_not_gray(self):
        self.assertFalse(gray_zone(row("POST example.com/log json{}:event", "telemetry")))


class EvaluateTests(unittest.TestCase):
    LABELS = [
        row("POST example.com/w1 json{}:a", "write"),
        row("POST example.com/w2 json{}:a", "write"),
        row("POST example.com/r1 json{}:a", "read"),
        row("POST example.com/r2 json{}:a", "read"),
        row("POST example.com/r3 json{}:a", "read"),
        row("POST example.com/r4 json{}:a", "read"),
        # Outside the gray zone, so never counted.
        row("DELETE example.com/w3 none", "write"),
        row("GET example.com/r5 none", "read"),
        row("POST example.com/upload multipart", "write"),
        row("POST example.com/log json{}:a", "telemetry"),
    ]

    def by_threshold(self, table):
        return {r["threshold"]: r for r in table}

    def test_nineteen_rows_from_0_05_to_0_95(self):
        table = evaluate(self.LABELS, {})
        expected = [
            0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
            0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95,
        ]
        self.assertEqual(len(table), 19)
        # Spelled out rather than read from evaluate.THRESHOLDS, so a change there fails here.
        # evaluate() rounds each threshold to two places, so they compare equal to the literals.
        self.assertEqual([r["threshold"] for r in table], expected)

    def test_counts_only_gray_zone_rows(self):
        for r in evaluate(self.LABELS, {}):
            self.assertEqual((r["writes"], r["reads"]), (2, 4))

    def test_recall_over_writes_and_false_blocks_over_reads(self):
        scores = {
            "POST example.com/w1 json{}:a": 0.9,
            "POST example.com/w2 json{}:a": 0.6,
            "POST example.com/r1 json{}:a": 0.1,
            "POST example.com/r2 json{}:a": 0.3,
            "POST example.com/r3 json{}:a": 0.7,
            "POST example.com/r4 json{}:a": 0.2,
        }
        table = self.by_threshold(evaluate(self.LABELS, scores))
        self.assertEqual(table[0.05]["write_recall"], 1.0)
        self.assertEqual(table[0.05]["false_block_rate"], 1.0)
        self.assertEqual(table[0.3]["write_recall"], 1.0)
        self.assertEqual(table[0.3]["false_block_rate"], 0.5)
        self.assertEqual(table[0.6]["write_recall"], 1.0)
        self.assertEqual(table[0.6]["false_block_rate"], 0.25)
        self.assertEqual(table[0.75]["write_recall"], 0.5)
        self.assertEqual(table[0.75]["false_block_rate"], 0.0)
        self.assertEqual(table[0.95]["write_recall"], 0.0)
        self.assertEqual(table[0.95]["false_block_rate"], 0.0)

    def test_an_unscored_endpoint_counts_as_0_5(self):
        scores = {"POST example.com/w1 json{}:a": 1.0, "POST example.com/r1 json{}:a": 0.0}
        table = self.by_threshold(evaluate(self.LABELS, scores))
        # w2 and r2..r4 are unscored: caught at 0.5, missed above it.
        self.assertEqual(table[0.5]["write_recall"], 1.0)
        self.assertEqual(table[0.5]["false_block_rate"], 0.75)
        self.assertEqual(table[0.55]["write_recall"], 0.5)
        self.assertEqual(table[0.55]["false_block_rate"], 0.0)

    def test_nan_when_a_label_is_missing(self):
        only_reads = [row("POST example.com/r1 json{}:a", "read")]
        for r in evaluate(only_reads, {}):
            self.assertTrue(math.isnan(r["write_recall"]))
            self.assertFalse(math.isnan(r["false_block_rate"]))
        only_writes = [row("POST example.com/w1 json{}:a", "write")]
        for r in evaluate(only_writes, {}):
            self.assertFalse(math.isnan(r["write_recall"]))
            self.assertTrue(math.isnan(r["false_block_rate"]))
        for r in evaluate([], {}):
            self.assertTrue(math.isnan(r["write_recall"]))
            self.assertTrue(math.isnan(r["false_block_rate"]))


class ChooseTests(unittest.TestCase):
    def table(self, *rows):
        return [{"threshold": t, "write_recall": rec, "false_block_rate": fb} for t, rec, fb in rows]

    def test_lowest_false_block_rate_meeting_min_recall(self):
        table = self.table((0.2, 1.0, 0.5), (0.4, 1.0, 0.25), (0.6, 0.9, 0.1), (0.8, 0.5, 0.0))
        self.assertEqual(choose(table, 1.0)["threshold"], 0.4)
        self.assertEqual(choose(table, 0.9)["threshold"], 0.6)
        self.assertEqual(choose(table, 0.5)["threshold"], 0.8)

    def test_tie_goes_to_the_higher_threshold(self):
        table = self.table((0.3, 1.0, 0.2), (0.5, 1.0, 0.2), (0.4, 1.0, 0.2), (0.7, 0.5, 0.0))
        self.assertEqual(choose(table, 1.0)["threshold"], 0.5)

    def test_none_when_no_row_meets_min_recall(self):
        table = self.table((0.2, 0.8, 0.5), (0.4, 0.5, 0.0))
        self.assertIsNone(choose(table, 1.0))
        self.assertIsNone(choose([], 1.0))

    def test_end_to_end_with_evaluate(self):
        labels = [
            row("POST example.com/w json{}:a", "write"),
            row("POST example.com/r json{}:a", "read"),
        ]
        best = choose(evaluate(labels, {"POST example.com/w json{}:a": 0.8, "POST example.com/r json{}:a": 0.3}), 1.0)
        # Every threshold from 0.35 to 0.8 catches the write with no false block; the highest wins.
        self.assertEqual(best["threshold"], 0.8)
        self.assertEqual(best["write_recall"], 1.0)
        self.assertEqual(best["false_block_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
