import unittest

from life_evolver.genome import Genome
from life_evolver.qd_evolution import ScoredGenome, _insert_archive
from life_evolver.simulation import EvaluationResult


class CellQDArchiveTests(unittest.TestCase):
    def test_archive_replaces_same_behavior_with_better_survival(self):
        archive = {}
        weaker = ScoredGenome(
            _result(survived=40, outside_ratio=0.05),
            Genome(frozenset({(1, 1)})),
        )
        stronger = ScoredGenome(
            _result(survived=49, outside_ratio=0.05),
            Genome(frozenset({(2, 2)})),
        )

        _insert_archive(archive, weaker)
        _insert_archive(archive, stronger)

        self.assertEqual(list(archive.values())[0].genome.cells, frozenset({(2, 2)}))


def _result(survived: int, outside_ratio: float) -> EvaluationResult:
    return EvaluationResult(
        fitness=0.0,
        survived_iterations=survived,
        final_entity_cells=100,
        max_entity_cells=100,
        escaped_cells=5,
        total_live_cells=105,
        failed=True,
        failure_reason="outside_ratio_exceeded",
        outside_ratio=outside_ratio,
    )


if __name__ == "__main__":
    unittest.main()

