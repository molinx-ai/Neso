<h1 align="center">
  <img src="./assets/neso-title-logo-v2-blue.png" alt="Neso" width="600">
</h1>

<p align="center"><em>Unlocking Robot-Use Capability in LLMs Efficiently via Reinforcement Learning</em></p>
<p align="center">MolinX Team</p>

<p align="center">
  <a href="https://molinx.com/research/neso/"><b>🌐 Homepage</b></a>
  &nbsp;|&nbsp;
  <a href="./assets/neso-technical-report.pdf"><b>📄 Paper</b></a>
  &nbsp;|&nbsp;
  <a href="https://huggingface.co/datasets/molinx-ai/Neso-18K"><b>🤗 Hugging Face</b></a>
</p>

> **Code release coming soon.**

## Introduction

Neso is a family of vision-language agents for closed-loop robot manipulation in 4B and 27B variants. Given a task instruction, RGB observations, and robot state, the agent issues end-effector commands and uses the resulting feedback to choose its next action.

Neso-27B learns from interaction with simulated tasks derived from LIBERO-Spatial, without expert demonstrations or an external action policy. Neso-4B is distilled from successful Neso-27B trajectories and further trained with reinforcement learning.

## Neso-RL

- **Tree-structured curriculum.** The policy practices prerequisite skills such as grasping and placing before training on full tasks.
- **Verifiable task progress.** Physical progress measured in simulation gives the policy a training signal on partially completed tasks.
- **Staged training.** Early stopping limits the cost of stalled rollouts. Later training shifts from turn-level supervision to trajectory-level rewards.

## Models

| Model | Base model | Post-training |
| --- | --- | --- |
| Neso-4B | Qwen3.5-4B | Trajectory distillation followed by on-policy RL |
| Neso-27B | Qwen3.8-27B | On-policy RL in simulation |

## Results

Post-training raises the Qwen3.8-27B backbone’s success rate on the original LIBERO-Spatial benchmark from **0.2% to 70.6%**.

| Benchmark | Neso-4B | Neso-27B |
| --- | ---: | ---: |
| LIBERO-Spatial | **71.6%** | 70.6% |
| LIBERO-Plus (Spatial) | 63.6% | **67.8%** |
| LIBERO-PRO (Spatial) | 59.2% | **68.2%** |
| LIBERO-Enhance Level 1 | 60.0% | **64.0%** |
| LIBERO-Enhance Level 2 | **68.0%** | 64.0% |
| LIBERO-Enhance Level 3 | 20.0% | **36.0%** |
| RoboDojo General Pick-up (zero-shot) | 8.7% | **60.0%** |

**Robot transfer.** Neso-27B trains in simulation with a single-arm Franka and transfers to the dual-arm ARX X5 in RoboDojo. On a physical OpenArm robot, it succeeds in **12 of 40 trials** across four tasks without real-robot fine-tuning.

**General benchmarks.** After robot-use post-training, both models stay within 4.34 percentage points of their respective backbones on ERQA and RealWorldQA, and within one point on IFBench. On LiveCodeBench v6, Neso-4B improves by **7.68 points** and Neso-27B by **0.75 points**.

## Citation

```bibtex
@misc{molinx2026neso,
  title = {Neso: Unlocking Robot-Use Capability in {LLMs} Efficiently via Reinforcement Learning},
  author = {{MolinX Team}},
  year = {2026},
  note = {Technical report}
}
```
