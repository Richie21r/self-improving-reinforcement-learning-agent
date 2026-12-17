# SIRA-T: Self-Improving Reinforcement Learning Agent with Transformer Policy

<p align="center">

**An Online Transformer-Based Actor-Critic Framework for Autonomous Decision Making**

**Deep Reinforcement Learning | Transformers | Adaptive Learning | Safe AI**

</p>

---

## Overview

SIRA-T (Self-Improving Reinforcement Learning Agent with Transformer Policy) is a research-oriented reinforcement learning framework designed to improve autonomous decision-making through continuous online learning and coordinated self-improvement mechanisms.

Traditional reinforcement learning agents often rely on static policies trained before deployment. SIRA-T explores an alternative approach in which the agent continuously updates its policy through environmental interaction.

The framework combines a Transformer-based Advantage Actor-Critic (A2C) architecture with five coordinated mechanisms:

1. Transformer-based temporal policy learning.
2. Automated curriculum scheduling.
3. Count-based intrinsic motivation.
4. Real-time safety verification.
5. Adaptive meta-learning rate adjustment.

The framework is implemented and experimentally evaluated using the CartPole-v1 environment from Gymnasium.

## Research Objectives

- Develop an online Transformer-based Actor-Critic reinforcement learning agent.
- Improve temporal state representation using self-attention.
- Introduce automated curriculum progression.
- Encourage exploration through count-based intrinsic rewards.
- Implement real-time action safety verification.
- Adapt learning rates based on observed training trends.
- Compare the proposed framework against a conventional A2C baseline.

## System Architecture

SIRA-T integrates five coordinated modules into a unified reinforcement learning training loop.

### 1. Transformer Actor-Critic

The policy network uses a Pre-LayerNorm Transformer encoder to process recent environmental observations.

**Architecture specifications:**

| Component | Configuration |
|---|---|
| Architecture | Transformer Actor-Critic |
| Embedding dimension | 128 |
| Attention heads | 4 |
| Transformer encoder layers | 1 |
| Feedforward dimension | 256 |
| Temporal attention window | 4 observations |
| Actor | Two-layer MLP |
| Critic | Two-layer MLP |
| Normalization | Pre-LayerNorm |

The Transformer provides temporal context for action selection, while separate actor and critic heads estimate action probabilities and state values.

### 2. Automated Curriculum Scheduler

The curriculum scheduler dynamically adjusts environment difficulty based on recent training performance.

| Stage | Maximum Steps |
|---|---:|
| Stage 0 | 100 |
| Stage 1 | 300 |
| Stage 2 | 500 |

A moving performance window is used to determine when the agent is ready to progress to the next stage.

### 3. Count-Based Intrinsic Motivation

The exploration module encourages the agent to visit previously unexplored states.

The intrinsic reward is calculated as:

\[
R_{\text{intrinsic}}(s_t)=\frac{\kappa}{\sqrt{N(s_t)}}
\]

Where:

- \(\kappa = 0.03\) is the exploration coefficient.
- \(N(s_t)\) represents the discretized state visit count.

The intrinsic reward decreases as a state becomes more familiar.

### 4. Real-Time Safety Verifier

The safety module checks selected physical state variables before executing an action.

It monitors:

- Cart position.
- Pole angle.

If a predefined threshold is exceeded, the verifier can override the selected action with a corrective action.

This provides a rule-based safety intervention mechanism within the CartPole environment.

### 5. Meta-Learning Rate Adapter

The meta-learning module monitors training reward trends and adjusts the optimizer learning rate.

- Evaluates reward trends over a 100-episode window.
- Increases learning rate conservatively when performance improves.
- Decreases learning rate when performance deteriorates.
- Limits adjustments to 5% per update.
- Maintains predefined upper and lower learning-rate bounds.

## Training Configuration

| Parameter | Configuration |
|---|---|
| Environment | CartPole-v1 |
| Reinforcement learning algorithm | A2C |
| Training episodes | 2,000 |
| Random seed | 42 |
| Discount factor | 0.99 |
| Initial learning rate | 0.003 |
| Optimizer | Adam |
| Gradient clipping | 0.5 |
| Entropy coefficient | 0.02 |
| Intrinsic reward coefficient | 0.03 |
| Baseline | Conventional MLP-based A2C |

The baseline uses the same A2C optimization approach without the additional SIRA-T self-improvement modules.

## Experimental Results

### Latest Training Run

The following results are from the supplied 2,000-episode training execution.

| Metric | SIRA-T | Baseline A2C |
|---|---:|---:|
| Final reward (last 200 episodes average) | 31.3 | 8.0 |
| Relative improvement | +291.2% | — |

Additional observations:

| Training Metric | Result |
|---|---:|
| Total episodes | 2,000 |
| Curriculum stage reached | Stage 1 |
| Curriculum advancement | Episode 214 |
| Unique states explored | 356 |
| Cumulative safety interventions | 2,166 |
| Final learning rate | 0.002687 |
| Execution time | 187 seconds |

*Results are specific to the supplied training run and are not guarantees of performance across different seeds or environments.*

### Training Visualization

The training script automatically generates a five-panel visualization covering:

1. Learning curves – SIRA-T versus baseline A2C.
2. Curriculum progression across training episodes.
3. Safety intervention frequency.
4. Unique state exploration coverage.
5. Illustrative module contribution breakdown.

![SIRA-T Training Results](sira_training_results.png)

## Technology Stack

| Technology | Application |
|---|---|
| Python | Core implementation |
| PyTorch | Neural networks and optimization |
| Gymnasium | Reinforcement learning environment |
| NumPy | Numerical computations |
| Matplotlib | Training visualization |
| SciPy | Scientific computing dependencies |
| Transformer Encoder | Temporal state representation |
| A2C | Actor-Critic policy optimization |

## Installation and Execution

### Prerequisites

- Python 3.11 or 3.12
- Visual Studio Code (recommended)
- Basic understanding of Python and reinforcement learning

### 1. Clone the repository

```bash
git clone https://github.com/Richie21r/SIRA-T.git
```

### 2. Navigate to the project

```bash
cd SIRA-T
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the training script

```bash
python SIRA_T_main_v3.py
```

The agent will execute 2,000 training episodes, compare its performance with the baseline A2C agent, and generate the training visualization.

### Generated Output

```text
sira_training_results.png
```

## Research Contributions

The project investigates the integration of:

- Online Transformer-based reinforcement learning.
- Temporal attention within an Actor-Critic architecture.
- Automated curriculum learning.
- Count-based exploration strategies.
- Rule-based safety intervention.
- Reward-trend-based learning rate adaptation.
- Modular self-improvement mechanisms.

The implementation provides an experimental foundation for studying coordinated self-improvement mechanisms in autonomous reinforcement learning agents.

## Limitations and Future Work

### Current Limitations

- Experimental evaluation is limited to CartPole-v1.
- The current safety verifier uses predefined environment-specific thresholds.
- State exploration uses discretized state representations.
- The supplied implementation uses a fixed training seed.
- Performance and generalization across environments require further evaluation.
- The module contribution percentages in the visualization are illustrative allocations, not independently measured ablation results.

### Future Enhancements

- Evaluate on additional Gymnasium environments.
- Extend the framework to continuous-control tasks.
- Conduct multi-seed statistical evaluation.
- Implement formal safety constraints and verification.
- Introduce adaptive curriculum generation.
- Investigate more advanced intrinsic motivation techniques.
- Evaluate transfer learning and generalization under environment changes.
- Perform controlled module-wise ablation studies.

## Research Documentation

The complete research paper is included in this repository.

**Research Title:**

*SIRA-T: A Self-Improving Reinforcement Learning Agent with Transformer-Based Actor-Critic Policy for Autonomous Decision Making.*

The paper covers the research motivation, novelty analysis, related work, mathematical formulation, architecture, implementation, experimental evaluation and future research directions.

## Authors

**Arshed Ayoob P P**

School of Computer Science and Engineering  
Vellore Institute of Technology, Vellore, India

**Sanjay Gandhi S**

School of Computer Science and Engineering  
Vellore Institute of Technology, Vellore, India

**Project Guide:** Dr. Madhan E S

### Contact

- GitHub: [Richie21r](https://github.com/Richie21r)
- Email: arshedayoob.p2025@vitstudent.ac.in

---

*Developed as an academic research project exploring self-improving reinforcement learning and Transformer-based autonomous decision-making systems.*
