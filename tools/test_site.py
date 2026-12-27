"""Negative admission checks for the static page, with no native/PyTorch import."""
import importlib.util
import json
import re
import statistics
import subprocess
import unittest

from build_site import BLOB, FILES, FIGURE, ROOT, STUDY, build_record, validate_page, validate_sources
from test_notes import PRIVATE_RECORD, found


class StaticPageTests(unittest.TestCase):
    def setUp(self):
        self.page = (ROOT / "site/index.html").read_text(encoding="utf-8")
        self.names = set(FILES.values()) | {"site-record.json"}

    def test_actual_sources_keep_retained_diagrams_and_local_routes(self):
        self.assertEqual(set(validate_sources()), set(FILES.values()))

    def test_rendering_receipt_matches_the_renderer_and_outputs(self):
        spec = importlib.util.spec_from_file_location(
            "render_pooling_example", ROOT / "docs/render_pooling_example.py")
        renderer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(renderer)
        self.assertEqual(renderer.check_receipt(), [])

    def test_page_names_the_project_first(self):
        self.assertIn("<title>Ragged Pool | Trinidy Farris</title>", self.page)
        head = self.page.index('<header class="site-head">')
        for later in ('<nav ', 'id="appearance"', "TRANSLATION.md"):
            with self.subTest(after=later):
                self.assertLess(head, self.page.index(later))
        self.assertLess(self.page.index("<h1>Ragged Pool</h1>"), self.page.index("<nav "))
        self.assertEqual(self.page.count("<h1"), 1)

    def test_diagram_record_links_leave_the_reader_text(self):
        for note in ("diagram source", "rendering receipt", "full size narrow edition"):
            with self.subTest(note=note):
                self.assertNotIn(note, self.page.lower())
        self.assertIn('href="site-record.json"', self.page)
        record = build_record("0" * 40, False, validate_sources())
        self.assertTrue(record["figure_source"].endswith(f"/{FIGURE}/docs/render_pooling_example.py"))
        self.assertTrue(record["figure_rendering_receipt"].endswith(f"/{FIGURE}/docs/ragged-pool-rendering.json"))
        self.assertEqual(set(record["figure_editions"].values()),
                         {"ragged-pool-obscur.png", "ragged-pool-obscur-narrow.png"})

    def test_font_and_glyph_notes_leave_the_reader_text(self):
        text = " ".join(self.page.lower().split())
        for note in ("inter when available", "system font", "glyph", "font download"):
            with self.subTest(note=note):
                self.assertNotIn(note, text)
        readme = " ".join((ROOT / "site/README.md").read_text(encoding="utf-8").lower().split())
        for note in ("system font fallbacks", "painted inter glyphs", "analytics"):
            with self.subTest(kept=note):
                self.assertIn(note, readme)

    def test_study_section_matches_its_record(self):
        record = json.loads((ROOT / "cuda/evidence/complete-call-study-windows-sm89-20261215.json")
                            .read_text(encoding="utf-8"))
        self.assertIn('<section id="cuda-study"', self.page)
        section = self.page.split('<section id="cuda-study"')[1].split("</section>")[0]
        text = " ".join(section.split())
        held, total = record["predictions_held"], record["predictions_total"]
        self.assertIn(f"Of {total} predictions committed before the run, {held} held "
                      f"and {total - held} missed.", text)
        medians = {case["name"]: {route: case["step"][route]["summary"]["median_us"] for route in "PC"}
                   for case in record["cases"]}
        calls = {route: [case["complete_call"][route]["summary"]["median_us"] for case in record["cases"]]
                 for route in "OP"}
        self.assertIn(f"from {min(calls['P']):.0f} to {max(calls['P']):.0f} microseconds", text)
        self.assertIn(f"reached {max(calls['O']) / 1000:.1f} milliseconds", text)
        self.assertEqual(len(medians), 14)
        self.assertEqual([name for name, step in medians.items() if step["C"] < step["P"]],
                         ["skewed_full_batch"])
        case = next(case for case in record["cases"] if case["name"] == "skewed_full_batch")
        self.assertEqual(case["prediction"]["step"]["predicted"], "C < P < O")
        self.assertTrue(case["prediction"]["step"]["held"])
        self.assertTrue(record["date"].startswith("2026-12-15"))
        self.assertIn(f"{case['longest_group']} of the {case['N']} items", text)
        self.assertIn(f"{case['step']['C']['summary']['median_us'] / 1000:.2f} milliseconds "
                      f"against {case['step']['P']['summary']['median_us'] / 1000:.2f}", text)
        for statement in ("December 15, 2026", "fourteen", "as predicted", "other thirteen",
                          "one RTX 4090", "one Windows machine", "no general speed claim"):
            with self.subTest(statement=statement):
                self.assertIn(statement, text)
        self.assertIn(f"/{STUDY}/cuda/COMPLETE_CALL.md", section)

    def test_triton_sentences_match_their_record(self):
        evidence = ROOT / "cuda/evidence"
        record = json.loads((evidence / "triton-kernel-study-windows-sm89-20261224.json").read_text(encoding="utf-8"))
        earlier = json.loads((evidence / "complete-call-study-windows-sm89-20261215.json").read_text(encoding="utf-8"))
        section = self.page.split('<section id="cuda-study"')[1].split("</section>")[0]
        text = " ".join(section.split())
        self.assertTrue(record["date"].startswith("2026-12-24"))
        self.assertIn("NVIDIA GeForce RTX 4090", record["environment"]["driver"])
        keys = ("name", "B", "N", "D", "dtype", "data_sha256")
        shapes = [[tuple(case[key] for key in keys) for case in study["cases"]] for study in (record, earlier)]
        self.assertEqual(shapes[0], shapes[1])
        self.assertEqual(len(record["cases"]), 14)
        held, total = record["predictions_held"], record["predictions_total"]
        self.assertIn(f"Of {total} predictions committed before that run, {held} held and {total - held} missed.", text)
        medians = {case["name"]: [case["complete_call"][route]["summary"]["median_us"] for route in "TA"]
                   for case in record["cases"]}
        change = {name: 100 * (triton / default - 1) for name, (triton, default) in medians.items()}
        lower = sorted(-percent for percent in change.values() if percent < 0)
        higher = sorted(percent for percent in change.values() if percent > 0)
        self.assertEqual((len(lower), len(higher)), (2, 12))
        self.assertIn("A complete call with the Triton kernel had a lower median than one with the default kernel "
                      f"on two shapes, by {lower[0]:.0f} and {lower[1]:.0f} percent, and a higher one on the other "
                      f"twelve, by {higher[0]:.0f} to {higher[-1]:.0f} percent, so the default stays.", text)
        builds = json.loads((evidence / "adaptive-kernel-builds-windows-sm89-20261226.json").read_text(encoding="utf-8"))
        run = builds["runs"][-1]
        self.assertTrue(run["card_warmed_before_every_shape"])
        self.assertEqual(run["builds"][-1]["revision"], "b3752dc")
        fewer = [name for name, percent in change.items() if percent < 0]
        self.assertEqual(sorted(fewer), ["one_long", "skewed"])
        times = {}
        for name in ("skewed", "one_long"):
            kernel = next(case for case in record["cases"] if case["name"] == name)["kernel_only"]["T"]["summary"]["median_us"]
            samples = []
            for turn in next(case for case in run["cases"] if case["name"] == name)["passes"]:
                if turn["revision"] == "b3752dc":
                    for block, clock in enumerate(turn["sm_clock_mhz_after_blocks"]):
                        if clock == 2865:
                            samples += turn["samples_us"][50 * block:50 * (block + 1)]
            self.assertGreaterEqual(len(samples), 100)
            times[name] = (statistics.median(samples), kernel)
        self.assertIn("Timed without the rest of the call, the changed kernel took "
                      f"{times['skewed'][0]:.1f} and {times['one_long'][0]:.1f} microseconds on those two shapes, where "
                      f"the Triton kernel had taken {times['skewed'][1]:.1f} and {times['one_long'][1]:.1f}. "
                      "The two kernels and their complete calls have not been timed together since the change.", text)
        for statement in ("December 24, 2026", "same fourteen shapes", "on one RTX 4090",
                          "one card in one machine and not a general speed claim"):
            with self.subTest(statement=statement):
                self.assertIn(statement, text)
        self.assertIn(f"/{STUDY}/cuda/TRITON_KERNEL.md", section)

    def test_capture_sentences_match_their_record(self):
        evidence = ROOT / "cuda/evidence"
        record = json.loads((evidence / "graph-capture-study-windows-sm89-20261226.json").read_text(encoding="utf-8"))
        earlier = json.loads((evidence / "triton-kernel-study-windows-sm89-20261224.json").read_text(encoding="utf-8"))
        section = self.page.split('<section id="cuda-study"')[1].split("</section>")[0]
        text = " ".join(section.split())
        self.assertTrue(record["date"].startswith("2026-12-26"))
        self.assertIn("NVIDIA GeForce RTX 4090", record["environment"]["driver"])
        self.assertEqual(record["environment"]["driver"], earlier["environment"]["driver"])
        routes = record["protocol"]["routes"]
        self.assertIn("a CapturedPool of the shape's own size, its copies, its replay and the read of the status",
                      routes["F"])
        self.assertIn("from static buffers that hold the batch", routes["G"])
        keys = ("name", "B", "N", "D", "dtype", "data_sha256")
        shapes = [[tuple(case[key] for key in keys) for case in study["cases"]] for study in (record, earlier)]
        self.assertEqual(shapes[0], shapes[1])
        held, total = record["predictions_held"], record["predictions_total"]
        self.assertIn(f"Of {total} predictions committed before that run, {held} held and {total - held} missed.", text)
        medians = [[case["complete_call"][route]["summary"]["median_us"] for route in "FGA"] for case in record["cases"]]
        change = [100 * (captured / default - 1) for captured, _, default in medians]
        lower = sorted(-percent for percent in change if percent < 0)
        higher = sorted(percent for percent in change if percent > 0)
        self.assertEqual((len(lower), len(higher)), (2, 12))
        self.assertLess(lower[0], 1)
        self.assertGreater(lower[1], 1)
        self.assertIn("With the copies of the inputs and that read, a complete call took longer than the default call on "
                      f"twelve of the fourteen shapes, by {higher[0]:.0f} to {higher[-1]:.0f} percent at the median. "
                      f"On one of the other two it took {lower[1]:.0f} percent less time, and on the last the two "
                      "medians were within 1 percent of each other.", text)
        self.assertTrue(all(replay < default for _, replay, default in medians))
        padded = sorted(100 * (case["complete_call"]["B"]["summary"]["median_us"]
                               / case["complete_call"]["A"]["summary"]["median_us"] - 1)
                        for case in record["cases"] if "B" in case["complete_call"])
        self.assertEqual(len(padded), 7)
        self.assertIn("With a larger graph that also serves other batch sizes, a complete call took longer than the "
                      "default call on all seven shapes timed that way, by "
                      f"{padded[0]:.0f} to {padded[-1]:.0f} percent.", text)
        for statement in ("December 26, 2026", "before the default kernel was changed that day", "same card and shapes",
                          "with a graph recorded for each shape",
                          "it needs the inputs already in the graph's own buffers",
                          "The replay of the graph alone had a lower median than the default call on all fourteen shapes",
                          "leaves the result of the input check unread",
                          "These times describe one card in one machine and are no general speed claim"):
            with self.subTest(statement=statement):
                self.assertIn(statement, text)
        self.assertIn(f"/{STUDY}/cuda/CUDA_GRAPH.md", section)

    def test_linked_notes_cite_no_private_record_at_their_pinned_revision(self):
        # A pinned link keeps showing the old text after a note changes, so read what it opens.
        links = sorted(set(re.findall(re.escape(BLOB) + r"/([0-9a-f]{40})/([^\"#]+\.md)", self.page)))
        self.assertIn((STUDY, "cuda/COMPLETE_CALL.md"), links)
        for revision, path in links:
            with self.subTest(note=path, revision=revision[:7]):
                shown = subprocess.run(["git", "-C", str(ROOT), "show", f"{revision}:{path}"],
                                       capture_output=True, timeout=15)
                self.assertEqual(shown.returncode, 0, "Reading a pinned note needs the full Git history")
                self.assertEqual(found(PRIVATE_RECORD, shown.stdout.decode("utf-8")), [])

    def test_missing_image_alternative_is_refused(self):
        changed = self.page.replace('alt="Conceptual CPU example:', 'data-description="Conceptual CPU example:')
        with self.assertRaisesRegex(ValueError, "Missing diagram alternative"):
            validate_page(changed, self.names)

    def test_missing_local_image_and_anchor_are_refused(self):
        for old, new, reason in [
            ('srcset="ragged-pool-obscur-narrow.png"', 'srcset="missing.png"', "Unpublished local"),
            ('href="#worked-example"', 'href="#missing-example"', "Missing page anchor"),
        ]:
            with self.subTest(reference=new):
                with self.assertRaisesRegex(ValueError, reason):
                    validate_page(self.page.replace(old, new), self.names)

    def test_late_preference_and_missing_no_script_default_are_refused(self):
        with self.assertRaisesRegex(ValueError, "Missing no-script"):
            validate_page(self.page.replace('data-appearance="obscur"', 'data-appearance="auto"'), self.names)
        changed = self.page.replace('<script src="appearance.js"></script>', '')
        changed = changed.replace('</head>', '<script src="appearance.js"></script></head>')
        with self.assertRaisesRegex(ValueError, "before styles"):
            validate_page(changed, self.names)


if __name__ == "__main__":
    unittest.main()

