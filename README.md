<h1 align="center">
  <img src="./assets/neso-logo.png" alt="Neso" width="600">
</h1>

<p align="center"><em>Unlocking Robot-Use Capability in LLMs Efficiently via Reinforcement Learning</em></p>
<p align="center">MolinX Team</p>

<p align="center">
  <a href="https://molinx.com/research/neso/"><b>🌐 Homepage</b></a>
  &nbsp;|&nbsp;
  <a href="./assets/neso-technical-report.pdf"><b>📄 Paper</b></a>
  &nbsp;|&nbsp;
  <a href="https://huggingface.co/collections/molinx-ai/neso"><b>🤗 Hugging Face</b></a>
</p>

![Neso overview](./assets/neso-overview.png)

## Introduction

Neso is a family of **4B and 27B robot-use agents** for closed-loop manipulation. From task instructions, RGB observations, and robot state, the models directly issue end-effector commands and use feedback to guide their next move.

- **Efficient RL without expert demonstrations.** Neso-27B learns robot control in simulation with approximately **1,000 H100-equivalent GPU-hours** of post-training, reaching **70.6%** on LIBERO-Spatial.
- **Zero-shot transfer.** Training on a single-arm Franka transfers to a dual-arm ARX X5 in RoboDojo and physical OpenArm tasks without further training.
- **Compact policy from reused experience.** Distilling **18K successful rollouts** and continuing with RL yields Neso-4B, reaching **71.6%** on LIBERO-Spatial with lower inference token usage.

## Neso-RL

<p align="center">
  <a href="./assets/neso-training-pipeline.webp"><img src="./assets/neso-training-pipeline.webp" alt="Neso training pipeline: curriculum and progress supervision train the 27B policy, whose successful rollouts train the 4B policy through distillation and continued RL." width="900"></a>
</p>

*Neso-27B learns through three RL stages; its successful rollouts then train Neso-4B through distillation and continued RL.*

- **Progress supervision.** Verifiable physical progress provides learning signals from partially completed tasks.
- **Tree-structured curriculum.** Grasping and placement subtasks unlock full tasks as prerequisite skills improve.
- **Staged annealing.** Later training disables context compaction, stops stalled rollouts early, and shifts from turn-level to trajectory-level supervision.

Training runs on **32 NVIDIA H20 GPUs**; H100-equivalent GPU-hours are calculated using theoretical peak TFLOPS at the same precision.

## Models

| Model | Base model | Post-training |
| ----- | --- | --- |
| [Neso-4B](https://huggingface.co/molinx-ai/Neso-4B) | Qwen3.5-4B | Supervised distillation on approximately 18K successful 27B rollouts, then on-policy RL |
| [Neso-27B](https://huggingface.co/molinx-ai/Neso-27B) | Qwen3.8-27B | On-policy RL in simulation |

**Neso-18K** contains successful multi-turn trajectories with visual observations, reasoning traces, tool calls, and execution feedback, curated from Neso-27B's RL rollouts. See the [dataset on Hugging Face](https://huggingface.co/datasets/molinx-ai/Neso-18K).

## Results

All robot post-training uses LIBERO-Spatial tasks. Success rates are reported below; **bold** marks the best result within each table.

**Robustness and task generalization**

| Model | Spatial | Spatial-Plus | Spatial-PRO | PRO drop ↓ | Enhance L3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| π₀.₅ | **98.2%** | **89.4%** | 68.0% | 30.2 pp | 4.0% |
| Fast-WAM | 96.6% | 71.3% | 46.7% | 49.9 pp | 0.0% |
| Neso-4B | 71.6% | 63.6% | 59.2% | 12.4 pp | 20.0% |
| Neso-27B | 70.6% | 67.8% | **68.2%** | **2.4 pp** | **36.0%** |

PRO drop is relative to original Spatial performance, in percentage points (pp). Enhance L3 tests goals requiring scene-grounded reasoning across 25 episodes.

<details>
<summary>Full Neso benchmark results</summary>

| Benchmark | Neso-4B | Neso-27B |
| --- | ---: | ---: |
| LIBERO-Spatial | **71.6%** | 70.6% |
| LIBERO-Plus (Spatial) | 63.6% | **67.8%** |
| LIBERO-PRO (Spatial) | 59.2% | **68.2%** |
| LIBERO-Goal | 26.6% | **30.4%** |
| LIBERO-Plus (Goal) | 23.0% | **26.5%** |
| LIBERO-PRO (Goal) | 20.8% | **24.4%** |
| LIBERO-Enhance Level 1 | 60.0% | **64.0%** |
| LIBERO-Enhance Level 2 | **68.0%** | 64.0% |
| LIBERO-Enhance Level 3 | 20.0% | **36.0%** |
| RoboDojo General Pick-up (zero-shot) | 8.7% | **60.0%** |
| RoboDojo three-task average (zero-shot) | 2.9% | **25.1%** |

Goal introduces unseen objectives. Enhance tests new objects/goals (L1), scene layouts (L2), and scene-grounded reasoning (L3), with 25 episodes per level. RoboDojo transfers from MuJoCo/Franka to Isaac Sim/dual-arm ARX X5; its average covers Solve Equation, General Pick-up, and Stack Bowls.

</details>

**Training efficiency**

<p align="center">
  <a href="./assets/neso-training-efficiency.webp"><img src="./assets/neso-training-efficiency.webp" alt="Neso-27B versus GRPO and DAPO: training rollout success and cumulative trajectories with a learning signal over H100-equivalent GPU-hours." width="900"></a>
</p>

*Training rollout success (left) and cumulative trajectories (right) versus H100-equivalent GPU-hours. Effective trajectories provide a nonzero training signal; these training curves are distinct from benchmark evaluation success rates.*

**Zero-shot real-robot transfer**

<p align="center">
  <a href="./assets/neso-openarm-trajectory.webp"><img src="./assets/neso-openarm-trajectory.webp" alt="Eight stages of an OpenArm category-matching trial: selecting the bowl containing oranges, approaching and grasping an orange, checking the grasp, and placing it in the matching bowl." width="900"></a>
</p>

*Neso-27B uses visual feedback to verify its grasp and place an orange in the bowl containing matching objects on OpenArm.*

| OpenArm task | Qwen3.8-27B | Neso-27B |
| --- | ---: | ---: |
| Bowl stacking | 0/5 | **5/10** |
| Object lifting | 0/5 | **2/10** |
| Category matching | 0/5 | **3/10** |
| Container selection | 0/5 | **2/10** |
| **Overall** | 0/20 (0%) | **12/40 (30%)** |

Entries are successful trials / total trials. Neither model receives real-robot fine-tuning; trial counts differ between models.

**Using additional tools without retraining**

| Neso-27B configuration | Average success | Gain over RGB-only |
| --- | ---: | ---: |
| RGB-only | 11.7% | — |
| + RGB triangulation | 19.2% | +7.5 pp |
| + RGB-D grounding | **31.7%** | **+20.0 pp** |
| + Both plugins | 30.8% | +19.1 pp |

Evaluated on a separate six-task RoboDojo subset (120 episodes, 20 per task), using the same checkpoint without retraining.

**Compact-model efficiency and transfer**

| Metric | Neso-4B | Neso-27B |
| --- | ---: | ---: |
| LIBERO-Spatial success ↑ | **71.6%** | 70.6% |
| Tokens per trajectory ↓ | **21,564** | 42,001 |
| Average interaction steps ↓ | **25** | 42 |
| RoboDojo three-task average success ↑ | 2.9% | **25.1%** |

Token and step counts are measured on completed LIBERO-Spatial episodes. Neso-4B uses **48.7% fewer tokens per trajectory**, while Neso-27B transfers more effectively to RoboDojo.

<details>
<summary>General capabilities before and after robot-use post-training</summary>

| Benchmark | Qwen3.5-4B | Neso-4B | Qwen3.8-27B | Neso-27B |
| --- | ---: | ---: | ---: | ---: |
| ERQA | 54.0 | 50.5 | **60.3** | 57.0 |
| RealWorldQA | 79.5 | 75.2 | **83.0** | 81.3 |
| IFBench | 59.2 | 58.3 | **77.5** | 77.2 |
| LiveCodeBench v6 | 55.8 | 63.5 | 90.3 | **91.1** |

Scores (%) are rounded to one decimal as in report Figure 9. The reported LiveCodeBench gains before rounding are +7.68 pp for Neso-4B and +0.75 pp for Neso-27B.

</details>

See the [technical report](./assets/neso-technical-report.pdf) for evaluation protocols and limitations, and the [project homepage](https://molinx.com/research/neso/) for robot demonstrations.

## Acknowledgement

Our Neso is built on top of [Qwen3.5](https://qwen.ai/blog?id=qwen3.5), [Qwen3.8](https://qwen.ai/blog?id=qwen3.8), [slime](https://github.com/THUDM/slime), [LIBERO](https://libero-project.github.io/main.html), [MuJoCo ](https://github.com/google-deepmind/mujoco) and [SGLang](https://github.com/sgl-project/sglang). We sincerely appreciate their open-source efforts.

## Citation

```bibtex
@misc{molinx2026neso,
  title = {Neso: Unlocking Robot-Use Capability in {LLMs} Efficiently via Reinforcement Learning},
  author = {{MolinX Team}},
  year = {2026},
  note = {Technical report}
}
```
