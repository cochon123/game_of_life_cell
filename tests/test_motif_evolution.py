import random
import unittest

from life_evolver.motif_evolution import behavior_key, quality_key
from life_evolver.motifs import MotifGenome, MotifPlacement, allowed_offsets
from life_evolver.simulation import ChallengeConfig, EvaluationResult


class MotifGenomeTests(unittest.TestCase):
    def test_motif_cells_stay_in_allowed_offsets(self):
        config = ChallengeConfig(
            iterations=1,
            arena_width=80,
            arena_height=60,
            entity_diameter=20,
        )
        rng = random.Random(5)
        genome = MotifGenome.random(config, rng, min_motifs=10, max_motifs=20)
        self.assertTrue(genome.to_cell_genome(config).cells <= allowed_offsets(config))

    def test_mutation_preserves_max_motifs(self):
        config = ChallengeConfig(entity_diameter=20, arena_width=80, arena_height=60)
        rng = random.Random(6)
        genome = MotifGenome(tuple(MotifPlacement("block", index % 10, index % 8) for index in range(8)))
        mutated = genome.mutate(
            config,
            rng,
            add_rate=1.0,
            remove_rate=0.0,
            move_rate=1.0,
            change_rate=1.0,
            max_motifs=8,
        )
        self.assertLessEqual(len(mutated.placements), 8)


class MotifArchiveTests(unittest.TestCase):
    def test_quality_key_prefers_survival_before_fitness(self):
        shorter_high_fitness = EvaluationResult(
            fitness=9999,
            survived_iterations=10,
            final_entity_cells=300,
            max_entity_cells=300,
            escaped_cells=0,
            total_live_cells=300,
            failed=True,
            failure_reason="stable_core_modified",
            outside_ratio=0.0,
        )
        longer_low_fitness = EvaluationResult(
            fitness=1,
            survived_iterations=11,
            final_entity_cells=20,
            max_entity_cells=20,
            escaped_cells=0,
            total_live_cells=20,
            failed=True,
            failure_reason="outside_ratio_exceeded",
            outside_ratio=0.1,
        )
        self.assertGreater(quality_key(longer_low_fitness), quality_key(shorter_high_fitness))

    def test_behavior_key_separates_failure_modes(self):
        common = {
            "fitness": 0.0,
            "survived_iterations": 50,
            "final_entity_cells": 50,
            "max_entity_cells": 50,
            "escaped_cells": 5,
            "total_live_cells": 55,
            "failed": True,
            "outside_ratio": 0.09,
        }
        core = EvaluationResult(failure_reason="stable_core_modified", **common)
        outside = EvaluationResult(failure_reason="outside_ratio_exceeded", **common)
        self.assertNotEqual(behavior_key(core), behavior_key(outside))


if __name__ == "__main__":
    unittest.main()

