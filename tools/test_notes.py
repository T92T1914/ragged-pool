"""Check that the CUDA study notes and example scripts can be read without records that only their author holds.

The text of a prediction is left out of the first person check, because a prediction
keeps the wording it was committed with before the run that judged it.
"""
import ast
import json
from pathlib import Path
import re
import unittest


CUDA = Path(__file__).resolve().parents[1] / "cuda"
PRIVATE_RECORD = re.compile(
    r"\bDecided \d+|\bfinish line\b|\bpath step \d+|\bcharter\b|\bmy desk\b|\bT chose\b|\bthe switch item\b", re.IGNORECASE)
# A line break in a script with the quotes, string prefix, backslash or comment mark around it.
LINE_BREAK = re.compile(r"""\s*["']?\s*\\?\n\s*(?:#+\s*|[A-Za-z]{0,2}["']\s*)?""")
FIRST_PERSON = re.compile(r"\b(?:I|[Mm]e|[Mm]y|[Mm]ine|[Mm]yself|[Ww]e|[Oo]ur|[Oo]urs)\b")

# Each pair is the heading a run of predictions starts at and the heading it ends before.
PREDICTIONS = {
    "COMPLETE_CALL.md": (
        ("## Predictions", "### The default"),
        ("### Where I expect a miss to come from", "## Limits"),
    ),
    "FORWARD_KERNEL.md": (
        ("## Predictions", "## Limits"),
        ("### Predictions for the switch", "### Limits of the switch"),
        ("### Predictions for the narrow rule", "### Limits of the narrow rule"),
    ),
    "CUDA_GRAPH.md": (),  # Its predictions are in the third person.
}
# Predictions that stand in a sentence outside those sections.
PREDICTED_SENTENCES = {
    "COMPLETE_CALL.md": (),
    "FORWARD_KERNEL.md": (
        "My estimate is that the two paths stay within 10 percent of each other from about 16 to 32 items "
        "at every width, and up to 64 for narrow rows, so the exact switch should cost little.",
        "After the cast to float32 I expect nearly every output to match the existing kernel exactly and "
        "the rest to differ by one unit in the last place.",
        "In float64 I expect differences of a few units in the last place for short groups, growing with "
        "the length of the group because the existing thread's rounding error grows along its long serial sum.",
        "The single thread admission scan stays as it is, and I expect the study to show it as the largest "
        "cost of a complete call on most shapes.",
    ),
    "CUDA_GRAPH.md": (),
}


def without_predictions(text, sections, sentences):
    """Return `text` with every prediction blanked out and its line numbers kept."""
    lines = text.split("\n")
    for start, end in sections:
        first = lines.index(start)
        last = lines.index(end, first)
        lines[first:last] = [""] * (last - first)
    text = "\n".join(lines)
    for sentence in sentences:
        if text.count(sentence) != 1:
            raise ValueError("expected this prediction once: " + sentence)
        text = text.replace(sentence, "")
    return text


def found(pattern, text):
    return [f"line {number}: {match.group()}" for number, line in enumerate(text.split("\n"), 1)
            for match in pattern.finditer(line)]


def unwrapped(script):
    """Return a script with every line break closed up, so a citation that wraps reads as one phrase."""
    return LINE_BREAK.sub(" ", script)


class StudyNoteTests(unittest.TestCase):
    def test_notes_cite_no_private_record(self):
        for name in PREDICTIONS:
            with self.subTest(note=name):
                text = (CUDA / name).read_text(encoding="utf-8")
                self.assertEqual(found(PRIVATE_RECORD, text), [])

    def test_example_scripts_cite_no_private_record(self):
        scripts = sorted((CUDA / "examples").glob("*.py"))
        self.assertIn("complete_call_study.py", [script.name for script in scripts])
        for script in scripts:
            with self.subTest(script=script.name):
                text = script.read_text(encoding="utf-8")
                self.assertEqual(found(PRIVATE_RECORD, text), [])
                self.assertEqual(PRIVATE_RECORD.findall(unwrapped(text)), [])

    def test_notes_keep_first_person_to_their_predictions(self):
        for name, sections in PREDICTIONS.items():
            with self.subTest(note=name):
                text = (CUDA / name).read_text(encoding="utf-8")
                rest = without_predictions(text, sections, PREDICTED_SENTENCES[name])
                self.assertEqual(found(FIRST_PERSON, rest), [])

    def test_a_private_record_and_first_person_are_reported(self):
        text = "## A\nUnder my Decided 43 it ran.\n## Predictions\nI expect a tie.\n## Limits\nNone.\n"
        rest = without_predictions(text, (("## Predictions", "## Limits"),), ())
        self.assertEqual(found(PRIVATE_RECORD, text), ["line 2: Decided 43"])
        self.assertEqual(found(FIRST_PERSON, rest), ["line 2: my"])

    def test_a_private_record_that_wraps_in_a_script_is_reported(self):
        for script, phrase in (
            ('"""It decides finish\n    line 6.\n    """', "finish line"),
            ('note = ("the reading T "\n        "chose before")', "T chose"),
            ('note = ("the reading T"\n        rf" chose before")', "T chose"),
            ('note = "the reading T " \\\n    "chose before"', "T chose"),
            ("x = 1  # Allowed by Decided\n# 43 alone.", "Decided 43"),
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(PRIVATE_RECORD.findall(unwrapped(script)), [phrase])

    def test_the_graph_study_starts_from_the_recorded_medians(self):
        def medians(date, study, scope, route):
            path = CUDA / "evidence" / f"{study}-windows-sm89-{date}.json"
            cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
            return {case["name"]: round(case[scope][route]["summary"]["median_us"], 2) for case in cases}

        script = ast.parse((CUDA / "examples" / "graph_study.py").read_text(encoding="utf-8"))
        recorded = next(ast.literal_eval(node.value) for node in script.body
                        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "RECORDED")
        kernel = medians("20261224", "triton-kernel-study", "kernel_only", "A")
        composition = medians("20261224", "triton-kernel-study", "complete_call", "C")
        earlier = medians("20261215", "complete-call-study", "complete_call", "C")
        kernel["empty_batch"] = 0.0  # No kernel runs, and the record's event pairs enclose no work.
        for name in ("narrowest_full_batch", "skewed_full_batch", "widest_singletons"):
            composition[name] = earlier[name]
        self.assertEqual(recorded, {name: (kernel[name], composition[name]) for name in kernel})
        rows = [line.split(" | ") for line in (CUDA / "CUDA_GRAPH.md").read_text(encoding="utf-8").splitlines()
                if line.startswith("| ") and line.count("|") == 9 and "`G" in line and "Case" not in line]
        self.assertEqual({row[0][2:].replace(" ", "_").lower(): row[1] for row in rows},
                         {name: f"{value:.1f}" if value else "" for name, value in kernel.items()})


if __name__ == "__main__":
    unittest.main()
