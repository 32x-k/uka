import unittest

import numpy as np

from glimmer_pclq_matrix import parse
from glimmer_pclq_quality import intervals, score


class MatrixTest(unittest.TestCase):
    def test_replay(self):
        text = ("glimmer backend: native\n[glimmer] fixed IB nodes=800\n"
                "resident model bytes=1234\nresident projection bytes=1200\n"
                "pclq prompt=2 prefill_s=0.1 ttft_s=0.2 replays=255 replay_s=5.0\n"
                "prompt: 12 13\ngenerated:" + " 42"*256 + "\n")
        result, stats = parse(text, [12, 13], "native")
        self.assertEqual(result, [42]*256)
        self.assertEqual(stats["replay"], 51)
        for bad in (text.replace("fixed IB", "fallback"), text.replace("255", "254"),
                    text.replace("12 13", "12 10"), text[:-4], text+text):
            with self.assertRaises(ValueError):
                parse(bad, [12, 13], "native")

    def test_scores(self):
        a = np.log([[3., 1.]])
        y = np.array([0])
        np.testing.assert_allclose(score(a, a, y), [[np.log(4/3), 1, 0, 0]])
        np.testing.assert_allclose(score(a, a[:, ::-1], y),
                                   [[np.log(4), 0, np.log(3)/2, np.log(3)]])
        for bad in (a[:0], a * np.nan, a[:, :1]):
            with self.assertRaises(ValueError):
                score(a, bad, y)
        with self.assertRaises(ValueError):
            score(a, a, np.array([2]))

    def test_native_adaptive(self):
        text = ("glimmer backend: native\n[glimmer] fixed IB nodes=941\n"
                "[glimmer] fixed IB nodes=1571\n[glimmer] fixed IB nodes=1577\n"
                "resident model bytes=1234\nresident projection bytes=1200\n"
                "gpu-spec rounds 102 handoffs 102 route-bytes 816\n"
                "speculative width auto: final 3, switches 8, probes 0, "
                "rounds 102 (w0 0, w3 96, w7 3, w15 3), drafted 354, "
                "accepted 154 (43.5%), target forwards 103, 60.62 tok/s\n"
                "prompt: 12 13\ngenerated:" + " 42"*256 + "\n")
        _, stats = parse(text, [12, 13], "native-gpu")
        self.assertEqual(stats["ib_nodes"], [941, 1571, 1577])
        for bad in (text.replace("nodes=941", "rejected nodes=941"),
                    text.replace("1571", "2049"), text.replace("1571", "0"),
                    text.replace("[glimmer] fixed IB nodes=1577\n", ""),
                    text.replace("handoffs 102", "handoffs 1")):
            with self.assertRaises(ValueError):
                parse(bad, [12, 13], "native-gpu")

    def test_blocks(self):
        rows = np.zeros((11264, 4))
        rows[8192:, 0] = 1
        ci = intervals(rows)
        for key, expected in (("all", 6/22), ("wiki", 0), ("code", 1)):
            np.testing.assert_allclose(ci[key]["ppl"], [np.exp(expected)]*3)


if __name__ == "__main__":
    unittest.main()
