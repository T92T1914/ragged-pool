"""Negative admission checks for the static page, with no native/PyTorch import."""
import importlib.util
import unittest

from build_site import FILES, FIGURE, ROOT, build_record, validate_page, validate_sources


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

