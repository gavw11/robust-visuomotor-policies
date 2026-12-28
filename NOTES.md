LeRobot commit: 822ae5f0ec819d363db869d706ef4aa5a307a252

## Dec 18: pretrained ACT check
- 7/10 (70%), 95% interval 39.7-89.2%

## Dec 20: seed 1 training
- ACT, 100K steps, batch size 8, about 3 hours
- Model: ~/lerobot/outputs/train/act_seed1/checkpoints/last/pretrained_model

## Dec 21: seed 1 baseline (working camera, d0)
Env seed 1000, 100 episodes, batch size 10

| Mode | Success | 95% interval | Approx. time |
|---|---|---|---|
| chunk | 76/100 (76%) | 66.8-83.3% | 2.1 s/episode |
| mean (coeff 0.01) | 82/100 (82%) | 73.3-88.3% | 3.3 s/episode |

- Results: results/runs/baseline/s1_chunk_d0 and s1_mean_d0

## Dec 21: Gate 1 repeat check (seed 1, mean, d0)
- Env seed 1000, 10 episodes, run twice: 4/10 and 4/10, identical episode by episode
- 95% interval 16.8-68.7%
- About 47 s per 10-episode run, including startup

## Dec 22: seeds 2 and 3 baseline (working camera, d0)
Env seed 1000, 100 episodes, batch size 10, 100K-step checkpoints

| Seed | Mode | Success | 95% interval |
|---|---|---|---|
| 2 | chunk | 65/100 (65%) | 55.3-73.6% |
| 2 | mean (coeff 0.01) | 66/100 (66%) | 56.3-74.5% |
| 3 | chunk | 66/100 (66%) | 56.3-74.5% |
| 3 | mean (coeff 0.01) | 70/100 (70%) | 60.4-78.1% |

3-seed average: chunk 69.0% (207/300), mean 72.7% (218/300)
Repeat check: matches the first 10 episodes of s1_mean_d0


## Dec 26: Baseline (no glitch)
100 episodes per run, env seeds 1000-1099. Success rate (95% Wilson interval).

| Mode   | Seed 1       | Seed 2       | Seed 3       |
|--------|--------------|--------------|--------------|
| chunk  | 76% (67-83%) | 65% (55-74%) | 66% (56-75%) |
| mean   | 82% (73-88%) | 66% (56-75%) | 70% (60-78%) |
| even   | 83% (74-89%) | 64% (54-73%) | 73% (64-81%) |
| median | 82% (73-88%) | 69% (59-77%) | 79% (70-86%) |

check_run.py (even, median): ALL CHECKS PASSED
Gate 2: PASS


## Pilot (black frames)
Seed 1, 50 episodes per run, env seeds 2000-2049. Success rate (95% Wilson interval).

| Mode   | 10 steps     | 50 steps     | 400 steps |
|--------|--------------|--------------|-----------|
| chunk  | 84% (71-92%) | 64% (50-76%) | 0% (0-7%) |
| mean   | 86% (74-93%) | 52% (39-65%) | 0% (0-7%) |
| median | 80% (67-89%) | 52% (39-65%) | 0% (0-7%) |

Gate 3: PASS
Headline durations (set 2026-12-28, before headline runs): 25, 50

## Curve and oracle (black frames)
Seed 1, 100 episodes per run. Success rate (95% Wilson interval).

| Steps | chunk        | mean         | even         | median       | oracle       |
|-------|--------------|--------------|--------------|--------------|--------------|
| 0     | 73% (64-81%) | 74% (65-82%) | 76% (67-83%) | 79% (70-86%) | 75% (66-82%) |
| 5     | 75% (66-82%) | 79% (70-86%) | 82% (73-88%) | 79% (70-86%) | not run      |
| 10    | 70% (60-78%) | 78% (69-85%) | 83% (74-89%) | 80% (71-87%) | not run      |
| 25    | 66% (56-75%) | 60% (50-69%) | 62% (52-71%) | 84% (76-90%) | 72% (63-80%) |
| 50    | 61% (51-70%) | 44% (35-54%) | 45% (36-55%) | 50% (40-60%) | 73% (64-81%) |
| 100   | 27% (19-36%) | 30% (22-40%) | 24% (17-33%) | 16% (10-24%) | 49% (39-59%) |
| 400   | 0% (0-4%)    | 0% (0-4%)    | 0% (0-4%)    | 0% (0-4%)    | not run      |

## Headline (black frames)
150 episodes per run, env seeds 5000-5149. Success rate (95% Wilson interval).

25 steps:

| Mode   | Seed 1             | Seed 2             | Seed 3             | Total           |
|--------|--------------------|--------------------|--------------------|-----------------|
| mean   | 67.3% (59.5-74.3%) | 54.7% (46.7-62.4%) | 72.7% (65.0-79.2%) | 292/450 (64.9%) |
| even   | 64.7% (56.7-71.9%) | 59.3% (51.3-66.9%) | 74.0% (66.4-80.4%) | 297/450 (66.0%) |
| median | 78.0% (70.7-83.9%) | 72.7% (65.0-79.2%) | 77.3% (70.0-83.3%) | 342/450 (76.0%) |
| oracle | 80.7% (73.6-86.2%) | 73.3% (65.7-79.8%) | 78.0% (70.7-83.9%) | 348/450 (77.3%) |

50 steps:

| Mode   | Seed 1             | Seed 2             | Seed 3             | Total           |
|--------|--------------------|--------------------|--------------------|-----------------|
| mean   | 52.7% (44.7-60.5%) | 34.0% (26.9-41.9%) | 47.3% (39.5-55.3%) | 201/450 (44.7%) |
| even   | 54.0% (46.0-61.8%) | 40.0% (32.5-48.0%) | 52.7% (44.7-60.5%) | 220/450 (48.9%) |
| median | 53.3% (45.4-61.1%) | 42.0% (34.4-50.0%) | 57.3% (49.3-65.0%) | 229/450 (50.9%) |
| oracle | 78.0% (70.7-83.9%) | 75.3% (67.9-81.5%) | 79.3% (72.2-85.0%) | 349/450 (77.6%) |

check_run.py (curve, oracle, headline): ALL CHECKS PASSED
