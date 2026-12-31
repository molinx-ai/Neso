<h1 align="center">⚡ Neso-Flash</h1>

<p align="center"><em><b>Decoupling Thinking and Acting for Fast Robot-Use Agents</b></em></p>
<p align="center"><i>MolinX Team</i></p>

<p align="center">
  <a href="https://molinx.com/research/neso-flash/"><b>🌐 Homepage</b></a>
  &nbsp;|&nbsp;
  <a href="https://raw.githubusercontent.com/molinx-ai/Neso/neso-flash/assets/Neso_Flash.pdf"><b>📄 Paper (PDF)</b></a>
  &nbsp;|&nbsp;
  <a href="https://molinx.com/research/neso-flash/#demos"><b>🎬 Demos</b></a>
  &nbsp;|&nbsp;
  <a href="https://huggingface.co/collections/molinx-ai/neso"><b>🤗 Hugging Face</b></a>
</p>

Neso-Flash uses one model in two roles. The **Thinker** chooses a subtask, such as picking up a bowl. The **Actor** checks each new camera view and adjusts the gripper’s position until it can grasp the bowl. The Actor then reports the outcome so the Thinker can plan the next subtask.

[![The Thinker breaks a task into subtasks. The Actor uses visual feedback to align the gripper, pick up a bowl, and place it on a plate.](./assets/neso-flash-method.webp)](https://molinx.com/research/neso-flash/#method)

Across 160 LIBERO episodes, Neso-Flash achieved **4.17× the action throughput** of Neso-27B and used **79.1% fewer output tokens per action**. Throughput measures actions per second spent waiting for the model, excluding simulation time. [See the full results](https://molinx.com/research/neso-flash/#results).

The Neso-Flash code will be released on this branch. The current code is for [Neso](https://github.com/molinx-ai/Neso/tree/main).
