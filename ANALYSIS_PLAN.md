# Analysis plan
Written 2026-12-23, before any glitch experiments. Later changes go at the bottom with a date.

## Question
When the camera goes black for d steps, does median voting give a higher success rate than ACT's default weighted mean?

## Setup
- ACT, ALOHA transfer cube (simulation), 3 training seeds
- Black frames; random glitch start for d < 400
- Compared modes share cube positions and glitch start steps

## Choosing the 2 glitch lengths
Pilot: seed 1, d = 10, 50, 400, 50 episodes each, env seeds from 2000.
- If the median-mean gap is larger in size at d = 10 than at d = 50: use 10 and 50
- Otherwise: use 25 and 50
Record the choice below before the main runs.

## Main test
- Median vs mean, 3 seeds x 150 new episodes per length (env seeds from 5000)
- Exact two-sided McNemar test at each length, disagreements added across seeds
- Holm correction across the 2 lengths; significant if adjusted p < 0.05
- Report the gap in points with a 95% bootstrap interval, resampling cube positions and keeping all 3 seeds together
- Report each seed separately and whether all 3 point the same way

## Secondary tests (one separate Holm group)
- Main runs: even average vs mean
- Seed 1 duration curve: median, even and full chunks vs mean at each length

## Descriptive only (no significance claims)
- Oracle success
- Action error vs share of bad plans
- Arm drift

## Rules
- No episodes excluded; crashed runs are rerun in full with the same settings
- Episode counts are not changed after seeing main results
- A non-significant result means "could not tell", not "equal"
- Claims cover this simulated task and black frames only

## Dated changes
