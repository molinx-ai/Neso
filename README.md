<h1 align="center">
  <img src="./assets/neso-logo.png" alt="Neso" width="600">
</h1>

<p align="center"><em><b>Unlocking Robot-Use Capability in LLMs Efficiently via Reinforcement Learning</b></em></p>
<p align="center"><i>MolinX Team</i></p>

<p align="center">
  <a href="https://molinx.com/research/neso/"><b>🌐 Homepage</b></a>
  &nbsp;|&nbsp;
  <a href="https://arxiv.org/abs/2612.02557"><b>📄 Technical Report</b></a>
  &nbsp;|&nbsp;
  <a href="https://huggingface.co/collections/molinx-ai/neso"><b>🤗 Hugging Face</b></a>
</p>

## Updates

- **December 31, 2026** — ⚡ Introducing [**Neso-Flash**](https://molinx.com/research/neso-flash/), a single model that plans subtasks as a Thinker and acts on live visual feedback as an Actor. [Explore the demos](https://molinx.com/research/neso-flash/#demos) and read the [Technical Report](https://raw.githubusercontent.com/molinx-ai/Neso/neso-flash/assets/Neso_Flash.pdf) on the [Neso-Flash branch](https://github.com/molinx-ai/Neso/tree/neso-flash).
- **November 30, 2026** — With [**Neso**](https://molinx.com/research/neso/), we trained 4B and 27B language models to control robots without expert demonstrations. Our [Technical Report](https://arxiv.org/abs/2612.02557) shows how skills learned in simulation transfer to a real robot.

<div align="center">
  <video
    src="https://github.com/user-attachments/assets/1fe94c18-422e-4e0f-9e0d-1c49006917f1"

    width="800"
    controls>
  </video>
</div>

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
| [Neso-4B](https://huggingface.co/molinx-ai/Neso-4B) | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | Supervised distillation on approximately 18K successful 27B rollouts, then on-policy RL |
| [Neso-27B](https://huggingface.co/molinx-ai/Neso-27B) | [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | On-policy RL in simulation |

**Neso-18K** contains successful multi-turn trajectories with visual observations, reasoning traces, tool calls, and execution feedback, curated from Neso-27B's RL rollouts. See the [dataset on Hugging Face](https://huggingface.co/datasets/molinx-ai/Neso-18K).

## Installation

Use Python 3.12 and a Codex CLI with plugin/hook support:

```bash
git clone --recurse-submodules https://github.com/molinx-ai/Neso.git
cd Neso
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Core dependencies are in [requirements.txt](./requirements.txt). Install simulators and assets separately, following their upstream instructions:

| Simulator | Installation | Environment variables |
| --- | --- | --- |
| LIBERO | [Upstream repository](https://github.com/Lifelong-Robot-Learning/LIBERO) | `LIBERO_PY_EXECUTABLE` |
| RoboDojo | [Upstream repository](https://github.com/RoboDojo-Benchmark/RoboDojo) | `ROBODOJO_ROOT`, `ROBODOJO_PY_EXECUTABLE` |

Set the interpreter variables to the corresponding simulator environment's Python executable; `--simulator-python` overrides them. Slime is pinned at `b2182cc5db977553455eb6e2e5c381eefbb35cfc` in `third_party/slime` and is only required by the Neso adapter.

| Service | Port |
| --- | --- |
| SGLang | `18000` |
| Neso adapter | `18001` |
| Interactive robot MCP | `18002` |

Examples bind to loopback. If changing a port, update its client URLs too. Rollout allocates its own MCP ports automatically.

## Inference

Two inference workflows are available: interactive use through Codex CLI/App, and batch rollout for evaluation. Both use Codex and robot MCP, with either a Neso checkpoint or an existing Codex model.

### 1. Interactive inference with Codex CLI/App

#### Start robot MCP

Choose one configuration and edit its task and initial state. For LIBERO:

```bash
mkdir -p runs
cat > runs/libero.mcp.json <<'JSON'
{
  "environment": "libero",
  "init_kwargs": {"suite": "libero_spatial", "task": 0},
  "reset_kwargs": {"init_state": 0}
}
JSON
python -m tools.run_mcp_server --config runs/libero.mcp.json
```

For RoboDojo:

```bash
mkdir -p runs
cat > runs/robodojo.mcp.json <<'JSON'
{
  "environment": "robodojo",
  "init_kwargs": {"task": "stack_blocks", "eval_seed": 0, "process_config": {"reward_mode": "native_benchmark"}},
  "reset_kwargs": {"layout_index": 0}
}
JSON
python -m tools.run_mcp_server --config runs/robodojo.mcp.json
```

RoboDojo offers 42-task `native_benchmark` mode and ten-task physical v6 rules. The example selects native mode. Each server owns one episode; restart it for a fresh initial state.

Copy the printed URL and token into `~/.codex/config.toml`. `ROBOT_MCP_TOKEN` can supply a fixed token; otherwise it is generated automatically.

```toml
[mcp_servers.robot]
url = "http://127.0.0.1:18002/mcp"
required = true
tool_timeout_sec = 300

[mcp_servers.robot.http_headers]
Authorization = "Bearer REPLACE_WITH_MCP_SERVER_TOKEN"
```

#### Use a Neso checkpoint

On a Linux GPU host, install the adapter dependencies and start SGLang:

```bash
git submodule update --init --recursive
pip install -e '.[adapter]'
pip install --no-deps -e ./third_party/slime
python -m sglang.launch_server \
  --model-path /path/to/neso-checkpoint --served-model-name Neso \
  --host 127.0.0.1 --port 18000 --context-length 65536 \
  --enable-strict-thinking --grammar-backend xgrammar
```

In another terminal, start the adapter with the same checkpoint:

```bash
python -m tools.run_codex_adapter --hf-checkpoint /path/to/neso-checkpoint \
  --sglang-url http://127.0.0.1:18000 --context-length 65536
```

Merge these model settings into the Codex configuration above. Put the top-level settings before any TOML tables:

```toml
model = "Neso"
model_provider = "molinx"
model_reasoning_effort = "medium"
model_context_window = 65536
model_auto_compact_token_limit = 57344

[model_providers.molinx]
name = "MolinX"
base_url = "http://127.0.0.1:18001/v1"
experimental_bearer_token = "neso-local"
wire_api = "responses"
supports_websockets = true
requires_openai_auth = false
```

The adapter supports `store=false` continuation over WebSocket. On the same connection,
send the latest `previous_response_id` and only new input items. After reconnecting,
send the full context without an ID. Omit `supports_websockets` to keep using HTTP.
After about 30 seconds without incoming data, the adapter sends a WebSocket Ping.
Clients that answer with Pong can stay idle between turns. If the peer remains
silent for about 15 more seconds, aiohttp closes the connection. The rollout
runner still owns the task session.

Open Codex CLI/App with the configuration above and give it the task instruction. Ask it to call `robot.init` once before controlling the robot.

| Model | Reasoning effort | Default |
| --- | --- | --- |
| Neso-27B | `low`, `medium`, `xhigh` | `medium` |
| Neso-4B | `medium` | `medium` |

Adapter defaults: `--max-context-images 512`, `--max-new-tokens 16384`, `--temperature 1.0`. `--record-dir` enables recordings. `--session-ttl 300` clears an interactive HTTP session after five minutes without a new request, including an active generation; `0` disables expiry. A later request with full history rebuilds the session. Rollout sessions are closed explicitly. Inspect `/neso/info` for the active configuration.

#### Use an existing Codex model

Keep your normal Codex model/provider settings and login, and add only the robot MCP configuration above. Start a new chat with the task instruction and call `robot.init` first. This mode needs neither SGLang nor the Neso adapter.

### 2. Batch inference and evaluation with rollout

Rollout manages robot MCP and Codex configuration automatically. For Neso, start SGLang and the adapter using the commands [above](#use-a-neso-checkpoint); the interactive MCP and Codex configuration steps are not needed.

Generate LIBERO tasks using [generate_eval_tasks.py](./tools/generate_eval_tasks.py):

```bash
PYTHONPATH="$PWD" "$LIBERO_PY_EXECUTABLE" -m tools.generate_eval_tasks \
  --suites libero_spatial libero_object libero_goal libero_10 \
  --output datasets/libero-4x10x50.jsonl
```

Each task uses initial states `0–49`; use `--init-states 0 1 2` for a smaller subset. The output file must be new. Plus/PRO/Enhance variants require their own task assets and lists.

Evaluate a Neso checkpoint with SGLang and the adapter already running:

```bash
python -m tools.run_rollout --tasks datasets/libero-4x10x50.jsonl \
  --output runs/neso-libero --adapter-url http://127.0.0.1:18001
```

Or evaluate an OpenAI model through Codex:

```bash
python -m tools.run_rollout --tasks datasets/libero-4x10x50.jsonl \
  --output runs/codex-libero --model YOUR_CODEX_MODEL \
  --auth-file "$HOME/.codex/auth.json"
```

The runner creates and closes each episode's simulator, MCP server and temporary Codex home; **do not start a separate MCP server for rollout**. Output directories must be new. Common options are `--concurrency 1`, `--repeat 1`, `--tool-timeout 300`, and `--reasoning-effort medium`. Run `python -m tools.run_rollout --help` for all parameters.

#### RoboDojo and geometry plugins

`--pipeline raw` is the default when no pipeline is specified in the task row. `triangulation` and `rgbd-grounding` support both simulators. RoboDojo also supports the combined `rgbd-triangulation` pipeline **via task JSONL**, not the current `--pipeline` CLI choices:

```json
{"prompt":"Stack the blocks.","metadata":{"pipeline":"rgbd-triangulation","robot":{"environment":"robodojo","init_kwargs":{"task":"stack_blocks","eval_seed":0,"process_config":{"reward_mode":"native_benchmark"}},"reset_kwargs":{"layout_index":0}}}}
```

Save your RoboDojo rows to a JSONL file and pass it with `--tasks`; omit `--pipeline` to retain each row's choice. The runner enables the required depth/stereo sensors and installs the selected geometry capabilities. RoboDojo evaluation disables shell tools and stops at 240 counted actions; an episode timeout applies only when explicitly configured.

Build portable geometry plugins with `python -m tools.build_codex_plugins --output plugins-built`. Optional positional IDs select `triangulation` or `rgbd-grounding`. Interactive use also requires a private `$CODEX_HOME/robot/robot-capabilities.json` [connection descriptor](./harness/common/robot_common_runtime/config.py) and matching simulator sensor flags; rollout configures these automatically.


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

See the [Technical Report](https://arxiv.org/abs/2612.02557) for evaluation protocols and limitations, and the [project homepage](https://molinx.com/research/neso/) for robot demonstrations.

## Community

Scan either QR code with WeChat to join Neso Discussion Group before December 25, 2026.

<p align="center">
  <img src="./assets/neso-wechat-group.png" width="500" alt="Neso wechat QR code.">
</p>

## Acknowledgement

Our Neso is built on top of [Qwen3.5](https://qwen.ai/blog?id=qwen3.5), [Qwen3.8](https://qwen.ai/blog?id=qwen3.8), [slime](https://github.com/THUDM/slime), [LIBERO](https://libero-project.github.io/main.html), [MuJoCo](https://github.com/google-deepmind/mujoco) and [SGLang](https://github.com/sgl-project/sglang). We sincerely appreciate their open-source efforts.

## Citation

```bibtex
@misc{molinx2026neso,
  title = {Neso: Unlocking Robot-Use Capability in {LLMs} Efficiently via Reinforcement Learning},
  author = {{MolinX Team}},
  year = {2026},
  note = {Technical report}
}
```
