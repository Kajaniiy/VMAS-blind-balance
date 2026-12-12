# VMAS Blind Balance

How robust is a team of identical, communication-free robots when one of them briefly loses its sensors?

This project studies that question in the [VMAS](https://github.com/proroklab/VectorizedMultiAgentSimulator) **Balance** scenario, using MAPPO with fully shared parameters, trained with [BenchMARL](https://github.com/facebookresearch/BenchMARL). It was done for a multi-agent reinforcement learning course.

**Colab notebook:** [Notebook](https://colab.research.google.com/drive/1rOEPL5Ytgz2F1PxEa4XV6MakpWwhKbxC?usp=sharing)

## What the project does

In Balance, four identical agents carry a line with a package on it up toward a goal. The package and the line must not touch the floor.

I add **blind events**: at each step with no event active, an event starts with probability `p`. It picks one agent at random and lasts `k` steps. During the event that agent's whole 16-number observation is replaced by zeros, but its chosen action is still applied. At most one agent is blind at a time.

The questions:

1. How much does a normally trained policy degrade as `p` and `k` grow?
2. How much of the damage is removed by simply training with blind events?
3. Does anonymous information about teammates (DeepSets) help on top of that?
4. Does memory (a GRU actor) help?
5. What does a blind agent actually do?

## Models

| Name | What it is |
| --- | --- |
| B0 | MAPPO, shared parameters, MLP, trained with no blind events |
| B1 | B0 evaluated with blind events (no retraining) |
| B2-mix | Same as B0, trained with blind events (`p` drawn per episode from 0.005 to 0.05, `k = 10`) |
| B2-p | Like B2-mix, but one model per `p` (one seed, used for a heatmap) |
| V1 | B2-mix plus an anonymous teammate set (relative position and velocity of the 3 teammates), processed by DeepSets |
| V2 | B2-mix with a GRU actor (exploratory, 2 seeds) |

All models use 9.6M training frames, `T = 100` steps per episode, and N = 4 agents.

## Repository layout

| File | Purpose |
| --- | --- |
| `common.py` | Builds every experiment with identical settings (MAPPO, batch sizes, devices, checkpoints) |
| `blind_balance.py` | Balance scenario with the blind-event logic (and the optional teammate observation) |
| `blind_task.py` | Plugs the blind scenario into BenchMARL |
| `b0.py` | Train B0 |
| `train_b2mix.py` | Train B2-mix |
| `train_b2.py` | Train a B2-p model for one `p` |
| `train_v1.py` | Train V1 (DeepSets with teammate set) |
| `train_v2.py` | Train V2 (GRU actor) |
| `evaluate.py` | Evaluate a checkpoint without blind events |
| `evaluate_blind.py` | Evaluate a checkpoint over a grid of `p` for one `k` and append to a CSV |
| `behaviour.py` | What blind agents do (forces, memory test) |
| `make_results.py` | Figures and key-cell tables from the results CSV |
| `make_clips.py`, `render_episode.py` | Render videos of episodes |
| `test_blind.py` | Checks the blind-event wrapper (no training needed) |

## Running on Google Colab

Colab Notebook contains ready commands in cells to pull this git repo and reproduce experiments. Refer to link above.


## Use of AI tools

I used Claude (Anthropic) to help me understand the project and the relevant MARL concepts, to draft parts of the code and to revise them after feedback. I reviewed the content and I am responsible for it and for every design decision in it.

