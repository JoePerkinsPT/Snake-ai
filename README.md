# 🐍 Snake AI - Deep Q-Network (DQN) Reinforcement Learning

A reinforcement learning agent that learns to play the classic Snake game using Deep Q-Networks (DQN). This project demonstrates systematic experimentation with neural network architectures, replay memory configurations, and environmental complexity to optimize learning performance.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-1.0+-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Key Results](#key-results)
- [Technologies](#technologies)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Experimental Results](#experimental-results)
- [Key Findings](#key-findings)

## 🎯 Overview

This project implements a Deep Q-Network (DQN) agent to play Snake, systematically exploring how different architectural choices affect learning:

- **Neural Network Architecture**: Width vs. depth trade-offs
- **Replay Memory Size**: Impact of buffer capacity on learning
- **Environmental Complexity**: Performance with obstacles

The agent uses an 11-dimensional state representation encoding danger detection, food position, and movement direction, with a 3-action space (turn left, straight, turn right).

## ✨ Features

- **Deep Q-Network Implementation**: PyTorch-based DQN with experience replay
- **Systematic Experimentation**: Controlled experiments across multiple dimensions
- **Real-time Visualization**: Training progress visualization with matplotlib
- **Reproducible Results**: Fixed random seeds for consistent experiments
- **Modular Architecture**: Clean separation of game logic, agent, and model
- **Performance Metrics**: Comprehensive tracking of scores, learning curves, and stability

## 🏆 Key Results

| Configuration | Architecture | Avg Score | Max Score | Status |
|--------------|-------------|-----------|----------|--------|
| **Wider Network** | 11 → 512 → 3 | **36.07** | **83** | ✅ Best |
| Small Memory | 11 → 256 → 3 | 33.53 | 71 | ✅ Good |
| Baseline | 11 → 256 → 3 | 32.02 | 69 | ✅ Baseline |
| Large Memory | 11 → 256 → 3 | 31.47 | 72 | ⚠️ Slight decrease |
| Deeper (3-layer) | 11 → 256 → 256 → 256 → 3 | 0.10 | 3 | ❌ Failed |
| Very Deep (5-layer) | 5 × 512 layers | 0.00 | 2 | ❌ Failed |

**Key Finding**: Widening the network (512 units) achieved a **12.6% improvement** over baseline, while deeper architectures completely failed to learn.

## 🛠 Technologies

- **Python 3.8+**
- **PyTorch** - Deep learning framework
- **NumPy** - Numerical computations
- **Pygame** - Game environment
- **Matplotlib** - Visualization

## 📦 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/JoePerkinsPT/snake-ai-dqn.git
   cd snake-ai-dqn
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Usage

### Training the Agent

Train the baseline agent:
```bash
python agent.py
```

The agent will:
- Train for 500 episodes by default
- Display real-time training progress
- Save the trained model to `./model/model.pth`
- Show live score visualization

### Playing Manually (Human Control)

Test the game environment manually:
```bash
python snake_game_human.py
```

**Controls:**
- `↑` / `W` - Move Up
- `↓` / `S` - Move Down
- `←` / `A` - Move Left
- `→` / `D` - Move Right

### Loading a Trained Model

Modify `agent.py` to load a pre-trained model:
```python
# In Agent class __init__ method
self.model.load_state_dict(torch.load('./model/model.pth'))
```

## 📁 Project Structure

```
snake-ai-dqn/
│
├── agent.py              # DQN agent implementation
├── model.py              # Neural network architecture
├── game.py               # Snake game environment
├── helper.py             # Visualization utilities
├── snake_game_human.py   # Human-playable version
│
├── requirements.txt      # Python dependencies
├── README.md            # This file
├── LICENSE              # MIT License
│
├── results/             # Experimental results and visualizations
│   ├── comparison_all_experiments.png
│   ├── training_curves.png
│   ├── learning_progression.png
│   ├── wider_network_training.png
│   └── baseline_training.png
│
└── model/               # Saved model files (created during training)
    └── model.pth
```

## 📊 Experimental Results

### Visualizations

![Comparison of All Experiments](results/comparison_all_experiments.png)
*Figure 1: Performance comparison across all experimental configurations*

![Training Curves](results/training_curves.png)
*Figure 2: Learning progression over 500 training episodes*

![Learning Progression](results/learning_progression.png)
*Figure 3: Detailed learning progression by experiment*

### Neural Network Architecture Experiments

**Baseline (11 → 256 → 3)**
- Average Score: 32.02 ± 12.86
- Maximum Score: 69
- Learning: Stable convergence

![Baseline Training](results/baseline_training.png)
*Baseline training curve for reference*

**Wider Network (11 → 512 → 3)**
- Average Score: 36.07 ± 12.70 ⭐ **Best Performance**
- Maximum Score: 83
- Improvement: +12.6% over baseline
- Learning: Fastest convergence, most stable

![Wider Network Training](results/wider_network_training.png)
*Training curve showing superior performance of wider network*

**Deeper Networks**
- 3-layer (11 → 256 → 256 → 256 → 3): Failed (0.10 avg)
- 5-layer (5 × 512): Failed (0.00 avg)
- **Finding**: Depth is detrimental for this task

### Replay Memory Experiments

- **Small Memory (10,000)**: 33.53 avg (+4.7%)
- **Baseline (100,000)**: 32.02 avg
- **Large Memory (500,000)**: 31.47 avg (-1.7%)

**Finding**: Smaller memory buffers can improve performance by focusing on recent experiences.

### Environmental Complexity

Adding a central wall obstacle rendered the task effectively unsolvable across all configurations, demonstrating the challenge of sparse rewards in complex environments.

## 🔍 Key Findings

1. **Width > Depth**: Increasing network width (512 units) significantly outperformed deeper architectures
2. **Optimal Memory Size**: Smaller replay buffers (10K) slightly outperformed larger ones (500K)
3. **Sparse Rewards**: The task's sparse reward structure makes it challenging for standard DQN
4. **Architecture Sensitivity**: Small changes in architecture can lead to complete learning failure

## 📝 Methodology

- **Training Episodes**: 500 per experiment
- **Optimizer**: Adam (lr=0.001)
- **Discount Factor**: γ = 0.9
- **Batch Size**: 1000
- **Epsilon Decay**: Linear from 0.8 to 0.0 over 80 episodes
- **Random Seed**: 42 (for reproducibility)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Joe Perkins**
- GitHub: [@JoePerkinsPT](https://github.com/JoePerkinsPT)

## 🙏 Acknowledgments

- Based on Deep Q-Network (DQN) architecture from Mnih et al. (2015)
- PyTorch deep learning framework
- Classic Snake game implementation

---

⭐ If you find this project interesting, please consider giving it a star!

