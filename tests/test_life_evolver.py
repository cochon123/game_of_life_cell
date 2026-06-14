import random
import unittest

import life_evolver.simulation as simulation
from life_evolver.evolution import evolvable_offsets
from life_evolver.genome import Genome, circular_offsets
from life_evolver.life import step
from life_evolver.simulation import (
    ChallengeConfig,
    entity_origin,
    evaluate_genome,
    initial_live_cells,
    stable_core,
)


class LifeRuleTests(unittest.TestCase):
    def test_blinker_oscillates(self):
        vertical = frozenset({(2, 1), (2, 2), (2, 3)})
        horizontal = frozenset({(1, 2), (2, 2), (3, 2)})
        self.assertEqual(step(vertical, width=5, height=5), horizontal)
        self.assertEqual(step(horizontal, width=5, height=5), vertical)


class GenomeTests(unittest.TestCase):
    def test_circular_offsets_fit_requested_box(self):
        offsets = circular_offsets(50)
        self.assertTrue(offsets)
        self.assertTrue(all(0 <= x < 50 and 0 <= y < 50 for x, y in offsets))

    def test_mutation_keeps_cells_inside_circle_offsets(self):
        rng = random.Random(1)
        offsets = circular_offsets(10)
        genome = Genome.random(offsets, density=0.5, rng=rng)
        mutated = genome.mutate(offsets, mutation_rate=1.0, rng=rng)
        self.assertTrue(mutated.cells <= set(offsets))

    def test_evolvable_offsets_exclude_protected_core_buffer(self):
        config = ChallengeConfig(
            iterations=1,
            arena_width=40,
            arena_height=40,
            entity_diameter=10,
        )
        entity_left, entity_top = entity_origin(config)
        forbidden = {
            (x + dx - entity_left, y + dy - entity_top)
            for x, y in stable_core(config)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
        }
        self.assertFalse(set(evolvable_offsets(config)) & forbidden)


class EvaluationTests(unittest.TestCase):
    def test_evaluation_returns_finite_result(self):
        rng = random.Random(2)
        offsets = circular_offsets(20)
        genome = Genome.random(offsets, density=0.2, rng=rng)
        config = ChallengeConfig(
            iterations=25,
            arena_width=80,
            arena_height=60,
            entity_diameter=20,
            glider_period=10,
        )
        result = evaluate_genome(genome, config)
        self.assertGreaterEqual(result.survived_iterations, 0)
        self.assertIsInstance(result.fitness, float)

    def test_initial_state_includes_protected_stable_core(self):
        config = ChallengeConfig(
            iterations=1,
            arena_width=40,
            arena_height=40,
            entity_diameter=10,
        )
        live_cells = initial_live_cells(Genome(frozenset()), config)
        self.assertTrue(stable_core(config) <= live_cells)

    def test_core_modification_fails_simulation(self):
        config = ChallengeConfig(
            iterations=5,
            arena_width=40,
            arena_height=40,
            entity_diameter=10,
            glider_period=99,
            max_outside_ratio=1.0,
        )
        entity_left, entity_top = entity_origin(config)
        disruptive_cells = {
            (entity_left + 3, entity_top + 4),
            (entity_left + 3, entity_top + 5),
            (entity_left + 3, entity_top + 6),
        }
        genome = Genome(
            frozenset((x - entity_left, y - entity_top) for x, y in disruptive_cells)
        )
        result = evaluate_genome(genome, config)
        self.assertTrue(result.failed)
        self.assertEqual(result.failure_reason, "stable_core_modified")

    def test_outside_ratio_fails_simulation(self):
        config = ChallengeConfig(
            iterations=1,
            arena_width=40,
            arena_height=40,
            entity_diameter=10,
            glider_period=99,
            max_outside_ratio=0.1,
        )
        result = evaluate_genome(Genome(frozenset()), config)
        self.assertTrue(result.failed)
        self.assertEqual(result.failure_reason, "outside_ratio_exceeded")

    def test_compiled_evaluation_matches_python_evaluation(self):
        if simulation.evaluate_compiled is None:
            self.skipTest("compiled evaluator unavailable")

        rng = random.Random(3)
        offsets = circular_offsets(16)
        genomes = [
            Genome(frozenset()),
            Genome.random(offsets, density=0.18, rng=rng),
        ]
        configs = [
            ChallengeConfig(
                iterations=20,
                arena_width=50,
                arena_height=40,
                entity_diameter=16,
                glider_period=7,
                max_outside_ratio=1.0,
                max_live_cells=10_000,
            ),
            ChallengeConfig(
                iterations=20,
                arena_width=50,
                arena_height=40,
                entity_diameter=16,
                glider_period=7,
                max_outside_ratio=1.0,
                max_live_cells=10_000,
                random_attack=True,
                attack_seed=123,
            ),
            ChallengeConfig(
                iterations=20,
                arena_width=50,
                arena_height=40,
                entity_diameter=16,
                glider_period=0,
                max_outside_ratio=1.0,
                max_live_cells=10_000,
            ),
        ]

        for genome in genomes:
            for config in configs:
                compiled_result = evaluate_genome(genome, config)
                compiled_evaluator = simulation.evaluate_compiled
                simulation.evaluate_compiled = None
                try:
                    python_result = evaluate_genome(genome, config)
                finally:
                    simulation.evaluate_compiled = compiled_evaluator

                self.assertEqual(
                    compiled_result.to_dict(),
                    python_result.to_dict(),
                )

    def test_lineage_scoring_does_not_count_attacker_as_body_escape(self):
        if simulation.evaluate_compiled is None:
            self.skipTest("compiled evaluator unavailable")

        normal = ChallengeConfig(
            iterations=20,
            arena_width=80,
            arena_height=60,
            entity_diameter=20,
            glider_period=5,
            max_outside_ratio=0.1,
            max_live_cells=10_000,
        )
        lineage = ChallengeConfig(
            iterations=20,
            arena_width=80,
            arena_height=60,
            entity_diameter=20,
            glider_period=5,
            max_outside_ratio=0.1,
            max_live_cells=10_000,
            lineage_scoring=True,
        )

        normal_result = evaluate_genome(Genome(frozenset()), normal)
        lineage_result = evaluate_genome(Genome(frozenset()), lineage)

        self.assertEqual(normal_result.failure_reason, "outside_ratio_exceeded")
        self.assertGreater(lineage_result.survived_iterations, normal_result.survived_iterations)
        self.assertEqual(lineage_result.outside_ratio, 0.0)

    def test_random_attack_lanes_are_seeded_and_deterministic(self):
        first = ChallengeConfig(
            arena_height=80,
            entity_diameter=30,
            glider_period=5,
            random_attack=True,
            attack_seed=11,
        )
        same = ChallengeConfig(
            arena_height=80,
            entity_diameter=30,
            glider_period=5,
            random_attack=True,
            attack_seed=11,
        )
        different = ChallengeConfig(
            arena_height=80,
            entity_diameter=30,
            glider_period=5,
            random_attack=True,
            attack_seed=12,
        )

        first_lanes = [simulation._glider_lane(iteration * 5, first) for iteration in range(8)]
        same_lanes = [simulation._glider_lane(iteration * 5, same) for iteration in range(8)]
        different_lanes = [
            simulation._glider_lane(iteration * 5, different) for iteration in range(8)
        ]

        self.assertEqual(first_lanes, same_lanes)
        self.assertNotEqual(first_lanes, different_lanes)

    def test_min_entity_cells_prevents_empty_core_success(self):
        config = ChallengeConfig(
            iterations=20,
            arena_width=80,
            arena_height=60,
            entity_diameter=20,
            glider_period=5,
            max_outside_ratio=0.1,
            max_live_cells=10_000,
            lineage_scoring=True,
            random_attack=True,
            attack_seed=99,
            min_entity_cells=8,
        )
        result = evaluate_genome(Genome(frozenset()), config)
        self.assertTrue(result.failed)
        self.assertEqual(result.failure_reason, "body_too_small")


if __name__ == "__main__":
    unittest.main()
