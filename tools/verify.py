"""Check repository links and reproduce selected calculations independently."""
import math
import re
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"\[[^\]\n]+\]\(([^ )]+)\)")
HEADING = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)


def anchors(markdown):
    found = set()
    for title in HEADING.findall(markdown):
        slug = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
        candidate = slug
        suffix = 1
        while candidate in found:
            candidate = f"{slug}-{suffix}"
            suffix += 1
        found.add(candidate)
    return found


def page_entries():
    report = ROOT / "audit" / "coverage.md"
    return dict(re.findall(
        r"^\| (L\d{2}|P\d{2}|T) \| [^|\n]+ \| (\d+) \|",
        report.read_text(encoding="utf-8"),
        flags=re.MULTILINE,
    ))


class RepositoryTests(unittest.TestCase):
    def test_links_and_anchors(self):
        for path in sorted(ROOT.rglob("*.md")):
            markdown = path.read_text(encoding="utf-8")
            self.assertNotIn("\ufffd", markdown, str(path))
            self.assertNotIn("\u2014", markdown, str(path))
            for link in LINK.findall(markdown):
                with self.subTest(path=path.relative_to(ROOT), link=link):
                    filename, _, anchor = unquote(link).partition("#")
                    destination = (path.parent / filename).resolve() if filename else path
                    self.assertTrue(destination.is_relative_to(ROOT))
                    self.assertTrue(destination.is_file())
                    if anchor:
                        self.assertIn(anchor, anchors(destination.read_text(encoding="utf-8")))

    def test_source_inventory(self):
        pages = page_entries()
        expected_lectures = {1, 2, 4, 5, 7, 8, 9, 10, 11, 12, 13, 15, 16}
        expected = {f"L{n:02}" for n in expected_lectures}
        expected.update(f"P{n:02}" for n in range(1, 17))
        expected.add("T")
        self.assertEqual(pages.keys(), expected)
        self.assertEqual(sum(map(int, pages.values())), 310)

    def test_table_widths(self):
        for path in sorted(ROOT.rglob("*.md")):
            width = None
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.startswith("|"):
                    width = None
                    continue
                cells = len(re.findall(r"(?<!\\)\|", line)) - 1
                if width is None:
                    width = cells
                self.assertEqual(cells, width, f"{path.relative_to(ROOT)}:{number}")

    def test_required_entry_points(self):
        for filename in (
            "AGENTS.md", "README.md", "CHANGELOG.md", "topics/index.md",
            "rules/instructor.md", "rules/notation.md", "rules/format.md",
            "verification/review.md", "verification/pitfalls.md",
            "audit/coverage.md", "assessment/test-2.md",
            "examples/test-2.md", "examples/test-2-practice.md",
        ):
            self.assertTrue((ROOT / filename).is_file(), filename)


class ReferenceCalculations(unittest.TestCase):
    def test_numeric_approximation_with_rounding(self):
        partial = sum(Fraction((-1)**n, math.factorial(n)) for n in range(7))
        self.assertEqual(partial, Fraction(53, 144))
        printed = Fraction(368, 1000)
        error_bound = abs(partial - printed) + Fraction(1, math.factorial(7))
        self.assertLess(error_bound, Fraction(1, 1000))
        self.assertLess(abs(math.exp(-1) - float(printed)), float(error_bound))

    def test_initial_value_problem_by_recurrence(self):
        coefficients = [Fraction(0), Fraction(1)]
        for n in range(5):
            square = sum(coefficients[j] * coefficients[n-j] for j in range(n+1))
            rhs = square + (1 if n == 1 else 0)
            coefficients.append(rhs / ((n+1)*(n+2)))
        self.assertEqual(coefficients[:7], [
            0, 1, 0, Fraction(1, 6), Fraction(1, 12), 0, Fraction(1, 90)
        ])

    def test_fourier_coefficients_and_parseval(self):
        def transformed_coefficient(n):
            return 7*math.cos(3*n)-5-2*(-1)**n

        for n in (1, 2, 7, 21):
            numerical = 0.0
            samples = 4000
            for left, right, value in ((0, 3, -5), (3, math.pi, 2)):
                width = (right-left)/samples
                numerical += value*width*sum(
                    math.sin(n*(left+(j+0.5)*width)) for j in range(samples)
                )
            expected = 2*transformed_coefficient(n)/(math.pi*n)
            self.assertAlmostEqual(2*numerical/math.pi, expected, delta=2e-6)

        stop = 30_000
        partial = sum((transformed_coefficient(n)/n)**2 for n in range(1, stop+1))
        expected_sum = math.pi*(63+4*math.pi)/2
        self.assertLessEqual(partial, expected_sum)
        self.assertLessEqual(expected_sum-partial, 196/stop)

        def interval_sum(left, right):
            return Fraction(left+right, 2)

        observed = (
            56*interval_sum(2, -2) + 6*interval_sum(-2, 5)
            + 12*interval_sum(5, -5) + 2*interval_sum(-5, 2)
            + 5 + 13*interval_sum(2, -2) - 5*2
        )
        self.assertEqual(observed, 1)

    def test_practice_parseval(self):
        def term(n):
            return (4*n*n-4*n+5)/(16*n**4-32*n**3-8*n*n+24*n+9)

        stop = 30_000
        partial = sum(term(n) for n in range(1, stop+1))
        expected_sum = math.pi**2/8
        self.assertLess(partial, expected_sum)
        self.assertAlmostEqual(partial, expected_sum, delta=1/stop)

    def test_degree_and_scale_at_new_center(self):
        h = Fraction(1, 2)
        log_series = math.log(8) + sum(
            float((-1)**(n-1)*(7*h/8)**n/n) for n in range(1, 31)
        )
        self.assertAlmostEqual(log_series, math.log(8+7*float(h)), places=12)
        rational = sum(Fraction((-2)**n, 7**(n+1))*h**n for n in range(25))
        self.assertAlmostEqual(float(rational), float(1/(7+2*h)), places=14)

    def test_uniform_bounds_in_both_variants(self):
        for n in (1, 2, 20, 200, 2000):
            arg = 2**(1/3)/n**(2/3)
            maximum = 2**(2/3)/(3*n**(4/3))
            self.assertAlmostEqual(arg**2/(1+n*n*arg**3), maximum, delta=maximum*1e-12)
            for scale in (0, 0.1, 0.7, 1, 1.5, 5, 100):
                x = scale*arg
                self.assertLessEqual(x**2/(1+n*n*x**3), maximum*(1+1e-12))
                x = scale*2/n**1.5
                self.assertLessEqual(x/(4+n**3*x*x), (1+1e-12)/(4*n**1.5))

    def test_exact_power_series_sums(self):
        log_partial = sum(Fraction(1,n*7**n) for n in range(1,21))
        self.assertAlmostEqual(float(log_partial), math.log1p(1/6), places=14)
        telescoping = sum(
            (Fraction(1,5)*(Fraction(1,n)-Fraction(1,n+5)) for n in range(1,101)),
            Fraction(),
        )
        self.assertEqual(telescoping, Fraction(137,300)-sum(Fraction(1,5*n) for n in range(101,106)))

    def test_fourier_transform_sign(self):
        xs = (0, 0.125, 1, 3.5, 10)
        for w in xs + tuple(-x for x in xs):
            from_laplace_integrals = (1/(1+1j*(w-1)) + 1/(1+1j*(w+1)))/2
            simplified = (w*w+2-1j*w**3)/(w**4+4)
            self.assertAlmostEqual(from_laplace_integrals, simplified, places=14)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    unittest.main(verbosity=2)
