"""Tests for the rule-based code explainer (no model download required)."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from explainer import explain, span, MAX_CHARS


def texts(code):
    return {s.line: s.text for s in explain(code)}


class TestExplainer(unittest.TestCase):
    def test_loop_and_condition(self):
        t = texts("total = 0\nfor n in range(1, 6):\n    if n % 2 == 0:\n        total += n\nprint(total)")
        self.assertEqual(sorted(t), [1, 2, 3, 4, 5])
        self.assertIn("up to, but not including, `6`", t[2])
        self.assertIn("remainder", t[3])

    def test_mutable_default_warning(self):
        self.assertIn("Watch out", texts("def f(x, items=[]):\n    return items")[1])

    def test_elif_else_try(self):
        t = texts("if a:\n    pass\nelif b:\n    pass\nelse:\n    pass\n"
                  "try:\n    pass\nexcept ValueError as e:\n    pass\nfinally:\n    pass")
        self.assertTrue(t[3].startswith("Otherwise, if"))
        self.assertIn(5, t)
        self.assertIn("ValueError", t[9])
        self.assertIn("always runs", t[11])

    def test_every_code_line_is_covered(self):
        code = "x = [\n    1,\n    2,\n]\n# note\nif x: print(x); print(1)\n"
        covered = set()
        for s in explain(code):
            covered.update(range(s.line, s.line + len(s.code.split("\n"))))
        self.assertEqual(covered, {1, 2, 3, 4, 5, 6})

    def test_code_is_not_executed(self):
        marker = Path(__file__).with_name("should_not_exist.tmp")
        explain(f"open({str(marker)!r}, 'w').write('x')")
        self.assertFalse(marker.exists())

    def test_errors(self):
        for bad in ["", "def (:", "x = 1\0", "#" * (MAX_CHARS + 1)]:
            with self.assertRaises(ValueError):
                explain(bad)

    def test_backticks_stay_inside_code_span(self):
        self.assertEqual(span("a`b"), "``a`b``")


if __name__ == "__main__":
    unittest.main(verbosity=2)
