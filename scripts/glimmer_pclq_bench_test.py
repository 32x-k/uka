import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from collections import Counter
from glimmer_pclq_bench import boundary_weights, main as bench_main, parse, schedule
from glimmer_pclq_summary import summarize
from glimmer_pclq_parity import (compare, decode_rate, gpu_dispatch, main, PROMPTS,
                                proposal_counts, require_backend)


class MetricsTest(unittest.TestCase):
    def test_fixed_parity(self):
        valid = "prompt: 200000 42\ngenerated:" + " 123" * 256 + "\n"
        compare(valid, valid)
        for bad in (valid[:-5], valid + valid, valid.replace(" 42", " 43"),
                    valid[:-5] + " 122", "PASS", valid + "generated: malformed"):
            with self.assertRaises(ValueError):
                compare(valid, bad)
        for bad in (valid + valid, valid.replace(" 123", " 202048"), valid[:-5]):
            with self.assertRaises(ValueError):
                compare(bad, bad)

    def test_decode_rate(self):
        plain = "gpu prefill 0.457 s (361.1 tok/s), decode 23.95 tok/s\n"
        spec = "pclq speculative decode 41.26 tok/s\n"
        self.assertEqual(decode_rate(plain, False), 23.95)
        self.assertEqual(decode_rate(spec, True), 41.26)
        for bad in ("PASS", plain, spec + plain, spec + spec, spec + "pclq speculative decode ?",
                    spec.replace("41.26", "0.0"), spec.replace("41.26", "nan"),
                    spec.replace("41.26", "9" * 400 + ".0")):
            with self.assertRaises(ValueError):
                decode_rate(bad, True)
        for bad in (spec, plain + "gpu prefill malformed", plain + plain):
            with self.assertRaises(ValueError):
                decode_rate(bad, False)

    def test_proposal_counts(self):
        for width, rounds, accepted in ((1, 154, 102), (3, 113, 145), (7, 102, 156),
                                        (15, 89, 169)):
            drafted = rounds * width
            valid = (f"speculative width {width}: rounds {rounds}, drafted {drafted}, "
                     f"accepted {accepted} ({100 * accepted / drafted:.1f}%), "
                     f"target forwards {rounds + 1}, 30.18 tok/s\n")
            self.assertEqual(proposal_counts(valid, width),
                             {"rounds": rounds, "drafted": drafted, "accepted": accepted})
            for bad in ("PASS", valid + valid, valid.replace(f"width {width}", "width auto"),
                        valid.replace(f"drafted {drafted}", "drafted 0"),
                        valid.replace(f"accepted {accepted}", "accepted 0"),
                        valid.replace(f"accepted {accepted}", "accepted 999"),
                        valid.replace("30.18 tok/s", "0.00 tok/s"),
                        valid.replace(f"{100 * accepted / drafted:.1f}%", "97.0%"),
                        valid.replace(f"forwards {rounds + 1}", f"forwards {rounds}")):
                with self.assertRaises(ValueError):
                    proposal_counts(bad, width)

    def test_adaptive_counts(self):
        valid = ("speculative width auto: final 7, switches 2, probes 1, rounds 111 "
                 "(w0 5, w3 96, w7 8, w15 2), drafted 374, accepted 146 (39.0%), "
                 "target forwards 112, 32.65 tok/s\n")
        actual = proposal_counts(valid, "auto")
        self.assertEqual(actual["rounds_by_width"], {"0": 5, "3": 96, "7": 8, "15": 2})
        self.assertEqual((actual["final_width"], actual["switches"], actual["probes"]),
                         (7, 2, 1))
        self.assertEqual((actual["rounds"], actual["drafted"], actual["accepted"]),
                         (111, 374, 146))
        fallback = ("speculative width auto: final 0, switches 0, probes 0, rounds 256 "
                    "(w0 255, w3 1, w7 0, w15 0), drafted 3, accepted 0 (0.0%), "
                    "target forwards 257, 28.43 tok/s\n")
        self.assertEqual(proposal_counts(fallback, "auto")["drafted"], 3)
        for old, new in (("final 7", "final 1"), ("w0 5", "w0 6"), ("w7 8", "w7 9"),
                         ("probes 1", "probes 107"), ("switches 2", "switches 112"),
                         ("374", "375"), ("146", "144"), ("39.0%", "42.0%"),
                         ("112", "111"), ("32.65", "0.00")):
            with self.assertRaises(ValueError):
                proposal_counts(valid.replace(old, new), "auto")
        for bad in (valid + valid, "PASS", valid.replace("width auto", "width 3"),
                    fallback.replace("drafted 3", "drafted 0")):
            with self.assertRaises(ValueError):
                proposal_counts(bad, "auto")

    def test_backend(self):
        ok = "glimmer backend: native\n"
        require_backend(ok, "native")
        require_backend("glimmer backend: aql", "aql")
        require_backend("", None)
        for bad in ("", ok * 2, ok + "glimmer backend: hip\n", "glimmer backend: hip",
                    "glimmer backend: native-alt", "prefix " + ok):
            with self.assertRaisesRegex(ValueError, "backend"):
                require_backend(bad, "native")

    def test_gpu_dispatch(self):
        self.assertEqual(gpu_dispatch("", 0, False), {})
        route = "gpu-spec rounds 67 handoffs 1 route-bytes 8\n"
        queue = "[aql] GPU rounds=67 packets=71539\n"
        ok = "glimmer backend: aql\n" + queue + route
        self.assertEqual(gpu_dispatch(ok, 67, True),
                         {"handoffs": 1, "route_bytes": 8, "packets": 71539})
        for worker in ("hip", "native"):
            log = f"glimmer backend: {worker}\ngpu-spec rounds 67 handoffs 67 route-bytes 536\n"
            self.assertEqual(gpu_dispatch(log, 67, True), {"handoffs": 67, "route_bytes": 536})
            with self.assertRaises(ValueError):
                gpu_dispatch(log + queue, 67, True)
        for bad in ("PASS", route, ok + route, ok + queue, ok.replace(queue, ""),
                    ok.replace(route, ""), ok.replace("71539", "134"), ok.replace("71539", "999999"),
                    ok.replace("=67", "=66"), ok.replace(" 67", " 66"), ok.replace(" 8", " 16"),
                    ok.replace("handoffs 1", "handoffs 2"), ok.replace("aql", "hip")):
            with self.assertRaises(ValueError):
                gpu_dispatch(bad, 67, True)
        with self.assertRaises(ValueError):
            gpu_dispatch(ok, 67, False)

    def test_replay(self):
        reference = "prompt: 200000 42\ngenerated:" + " 123" * 256 + "\n"
        with TemporaryDirectory() as root:
            folder = Path(root)
            for key in PROMPTS:
                (folder / f"{key}.plain").write_text(reference)
            args = ["parity", "--binary", "uka", "--model", "base", "--cache", "cache",
                    "--bf16", "bf16", "--drafter", "draft", "--reference", root,
                    "--replay-prompts", "--draft-width", "7", "--out", str(folder / "logs")]

            def replay(cmd, path, sensor):
                self.assertEqual(cmd[cmd.index("--backend") + 1], selected)
                tagged = reference + f"glimmer backend: {selected}\n"
                self.assertNotIn("--chat", cmd)
                source = Path(cmd[cmd.index("--prompt-file") + 1])
                self.assertEqual(source.read_text(), "200000 42")
                self.assertEqual(source.stem, path.stem)
                if path.suffix == ".plain":
                    self.assertNotIn("--gpu-spec", cmd)
                    return tagged, {}
                self.assertEqual("--gpu-spec" in cmd, selected == "aql")
                if selected == "aql":
                    tagged += ("[aql] GPU rounds=113 packets=106447\n"
                               "gpu-spec rounds 113 handoffs 1 route-bytes 8\n")
                self.assertEqual(cmd[cmd.index("--draft-width") + 1], width)
                if width == "auto":
                    return (tagged + "speculative width auto: final 3, switches 1, probes 0, "
                            "rounds 113 (w0 0, w3 113, w7 0, w15 0), drafted 339, "
                            "accepted 145 (42.8%), target forwards 114, 42.11 tok/s\n"), {}
                return (tagged + "speculative width 7: rounds 102, drafted 714, "
                        "accepted 156 (21.8%), target forwards 103, 31.25 tok/s\n"), {}

            for width, selected in (("7", "hip"), ("auto", "native"), ("auto", "aql")):
                args[args.index("--draft-width") + 1] = width
                args[-1] = str(folder / (width + selected))
                cli = args + ["--backend", selected]
                if selected == "aql":
                    cli.remove("--draft-width")
                    cli.remove("auto")
                    cli.append("--gpu-spec")
                with patch("sys.argv", cli), patch("glimmer_pclq_parity.run",
                                                    side_effect=replay) as run:
                    with patch("builtins.print"):
                        main()
                    self.assertEqual(run.call_count, 2 * len(PROMPTS))

    def test_boundary_weights(self):
        with TemporaryDirectory() as root:
            base = Path(root)
            old, first, second = base / "old", base / "first", base / "second"
            old.mkdir()
            self.assertIsNone(boundary_weights(old))
            args = ["bench", "sweep", "--binary", "uka", "--base", "base", "--cache", "cache",
                    "--bf16", root]
            with patch("glimmer_pclq_bench.sweep") as run:
                with patch("sys.argv", args + ["--out", str(first)]):
                    bench_main()
                self.assertEqual(boundary_weights(first), str(base.resolve()))
                with patch("sys.argv", args + ["--previous", str(first), "--out", str(second)]):
                    bench_main()
                self.assertEqual(run.call_count, 2)
                with patch("sys.argv", args + ["--previous", str(old), "--out", str(base / "bad")]):
                    with self.assertRaises(SystemExit), patch("sys.stderr"):
                        bench_main()
                self.assertFalse((base / "bad").exists())
                self.assertEqual(run.call_count, 2)
            with self.assertRaisesRegex(ValueError, "boundary weights"):
                summarize([old, first], 1, base / "mixed")

    def test_schedule(self):
        sequence = schedule(1, 2048, 1048576)
        self.assertEqual(list(Counter(sequence).values()), [4]*6 + [3, 2, 1, 1])
        self.assertEqual(sequence[9:12], [1048319, 262144, 131072])
        self.assertEqual(schedule(2, 2048, 1048576),
                         [2048,4096,8192,16384,16384,8192,4096,2048])
        with self.assertRaises(ValueError):
            schedule(2, 32768, 65536)

    def test_gate(self):
        valid = ("pclq prompt=17 prefill_s=0.5 ttft_s=0.51 replays=255 replay_s=5.0\n"
                 "generated:" + " 123" * 256 + "\n")
        self.assertEqual(parse(valid,17), ([123]*256,(34.,51.,.51)))
        for bad in (valid[:-5],valid+valid,valid.replace("=255","=256"),
                    valid.replace("0.51","0.49"),valid.replace(" 123"," 202048"),
                    valid.replace("=17","=18"),valid.replace("5.0","0.0"),"PASS",
                    valid + "generated: truncated", valid + "pclq prompt=17 prefill_s="):
            with self.assertRaises(ValueError):
                parse(bad,17)


if __name__ == "__main__":
    unittest.main()
