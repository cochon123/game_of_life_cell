import tempfile
import unittest
from pathlib import Path

from life_evolver.oscillator import (
    analyze_pattern,
    connected_components,
    load_pattern,
    locally_novel,
    save_pattern_json,
    save_rle,
    search_oscillators,
    SearchConfig,
)


class OscillatorDetectionTests(unittest.TestCase):
    def test_detects_blinker_as_oscillator(self):
        blinker = frozenset({(0, 1), (1, 1), (2, 1)})
        result = analyze_pattern(blinker, max_steps=10)
        self.assertTrue(result.found)
        self.assertEqual(result.kind, "oscillator")
        self.assertEqual(result.period, 2)
        self.assertEqual(result.displacement, (0, 0))

    def test_detects_block_as_still_life(self):
        block = frozenset({(0, 0), (1, 0), (0, 1), (1, 1)})
        result = analyze_pattern(block, max_steps=10)
        self.assertTrue(result.found)
        self.assertEqual(result.kind, "still_life")
        self.assertEqual(result.period, 1)

    def test_detects_glider_as_spaceship(self):
        glider = frozenset({(1, 0), (2, 1), (0, 2), (1, 2), (2, 2)})
        result = analyze_pattern(glider, max_steps=10)
        self.assertTrue(result.found)
        self.assertEqual(result.kind, "spaceship")
        self.assertEqual(result.period, 4)
        self.assertNotEqual(result.displacement, (0, 0))

    def test_known_blinker_is_not_locally_novel(self):
        blinker = frozenset({(0, 1), (1, 1), (2, 1)})
        result = analyze_pattern(blinker, max_steps=10)
        self.assertFalse(locally_novel(blinker, result))

    def test_connected_components_splits_disconnected_patterns(self):
        pattern = frozenset({(0, 0), (1, 0), (10, 10), (11, 10)})
        self.assertEqual(len(connected_components(pattern)), 2)


class OscillatorIOTests(unittest.TestCase):
    def test_json_round_trip(self):
        pattern = frozenset({(2, 2), (3, 2), (4, 2)})
        result = analyze_pattern(pattern, max_steps=10)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pattern.json"
            save_pattern_json(path, pattern, result)
            self.assertEqual(load_pattern(path), frozenset({(0, 0), (1, 0), (2, 0)}))

    def test_rle_export_writes_life_header(self):
        pattern = frozenset({(0, 0), (1, 0), (2, 0)})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pattern.rle"
            save_rle(path, pattern)
            text = path.read_text(encoding="utf-8")
            self.assertIn("rule = B3/S23", text)
            self.assertTrue(text.rstrip().endswith("!"))

    def test_search_finds_known_seed_when_mutation_disabled(self):
        blinker = frozenset({(0, 1), (1, 1), (2, 1)})
        with tempfile.TemporaryDirectory() as tmp:
            discoveries = search_oscillators(
                SearchConfig(
                    attempts=3,
                    max_steps=10,
                    seed=1,
                    output_dir=Path(tmp),
                    width=5,
                    height=5,
                    mutation_rate=0.0,
                    seed_pattern=blinker,
                )
            )
            self.assertTrue(any(result.kind == "oscillator" for _, result in discoveries))


if __name__ == "__main__":
    unittest.main()
