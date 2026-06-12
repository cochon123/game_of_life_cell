# Game of Life Entity Evolution

This repository contains an experiment harness for evolving Conway Game of Life
entities that can resist periodic glider attacks.

The first task is:

- create an entity no larger than a `50 x 50` circular footprint
- place it in a bounded Life arena
- launch gliders at it periodically
- score whether it preserves a stable center block for at least `1000` iterations
- fail if more than 10% of live cells are outside the initial entity square
- keep the center block and its immediate neighbor ring out of the mutable genome
- improve candidates over generations with selection, crossover, and mutation

The learning loop is a genetic algorithm, so candidates are not sampled randomly
forever. Each generation keeps the strongest patterns, recombines them, mutates
them, and evaluates the descendants against the shooter.

## Quick Start

Run a short smoke evolution:

```bash
python3 -m life_evolver evolve --generations 5 --population 12 --iterations 200
```

Run the default 1000 iteration challenge:

```bash
python3 -m life_evolver evolve --generations 40 --population 48 --iterations 1000
```

Evaluate and render a saved genome:

```bash
python3 -m life_evolver evaluate artifacts/best.json --render-every 50
```

Record a saved genome:

```bash
python3 -m life_evolver record artifacts/best.json --output artifacts/resistance.mp4
```

Run tests:

```bash
python3 -m unittest discover -s tests
```

## Outputs

Evolution writes JSON artifacts to `artifacts/` by default:

- `best.json`: best genome seen so far
- `run.jsonl`: one stats record per generation

Each genome stores live cell offsets inside the circular entity footprint and can
be reused for later evaluation.
