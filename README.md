# Federated Learning

Simulation framework for federated learning with FedAvg, FedProx, and differential privacy, built with PyTorch.

## Algorithms
| Algorithm | Key Feature | Use Case |
|---|---|---|
| FedAvg | Weighted averaging | Standard FL |
| FedProx | Proximal term | Heterogeneous clients |

## Quick Start
```bash
pip install -r requirements.txt

# Run FedAvg on MNIST
python -m simulation.simulator --dataset mnist --algorithm fedavg --rounds 100

# Run FedProx on CIFAR-10
python -m simulation.simulator --dataset cifar10 --algorithm fedprox --mu 0.01

# Custom configuration
python -m simulation.simulator --dataset mnist --clients 20 --frac 0.3 --non-iid 0.5
```

## Features
- IID and non-IID data partitioning (Dirichlet, label skew)
- Client sampling with configurable fraction
- Convergence and communication efficiency metrics
- Comparative plots across algorithms
- TensorBoard and WandB logging
- GPU acceleration

## GPU Support
NVIDIA CUDA ✅, AMD ROCm ✅ via HIP, CPU ✅

## Project Structure
```
federated-learning/
├── algorithms/       # FL algorithms (FedAvg, FedProx)
├── simulation/       # FL simulation orchestrator
├── data/             # Data partitioning utilities
├── models/           # Example models
├── visualization/    # Training visualization
└── requirements.txt
```

## License
MIT
