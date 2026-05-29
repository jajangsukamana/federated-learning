"""
Federated Learning Simulation Orchestrator.

Main entry point for running FL simulations with configurable
datasets, algorithms, and data partitioning strategies.
Supports FedAvg, FedProx, differential privacy options, 
IID/Non-IID partitions, and logs metrics for visualization.
"""

import argparse
import logging
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# Add parent dir to path for direct execution
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms import FedAvgServer, FedAvgClient, FedProxServer, FedProxClient
from data.partition import (
    iid_split,
    dirichlet_split,
    extreme_non_iid_split,
    get_data_distribution_stats,
)
from models import CNNMNIST, CNNCIFAR
from visualization.dashboard import FLVisualizer

logger = logging.getLogger(__name__)


def get_dataset(
    dataset_name: str,
    data_dir: str = "./data",
    download: bool = True,
) -> Tuple[Subset, Subset, int, int]:
    """
    Load a dataset by name.

    Args:
        dataset_name: 'mnist' or 'cifar10'.
        data_dir: Directory to store downloaded data.
        download: Whether to download if not found.

    Returns:
        Tuple of (train_dataset, test_dataset, num_classes, input_channels).
    """
    dataset_name = dataset_name.lower()

    if dataset_name == "mnist":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        train_dataset = datasets.MNIST(
            root=data_dir, train=True, download=download, transform=transform
        )
        test_dataset = datasets.MNIST(
            root=data_dir, train=False, download=download, transform=transform
        )
        return train_dataset, test_dataset, 10, 1

    elif dataset_name == "cifar10":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        train_dataset = datasets.CIFAR10(
            root=data_dir, train=True, download=download, transform=transform
        )
        test_dataset = datasets.CIFAR10(
            root=data_dir, train=False, download=download, transform=transform
        )
        return train_dataset, test_dataset, 10, 3

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}. Use 'mnist' or 'cifar10'.")


def partition_data(
    dataset: Subset,
    num_clients: int,
    partition_type: str = "iid",
    alpha: float = 0.5,
    classes_per_client: int = 2,
    seed: int = 42,
) -> Dict[int, Subset]:
    """
    Partition a dataset among clients.

    Args:
        dataset: Full training dataset.
        num_clients: Number of clients.
        partition_type: 'iid', 'dirichlet', or 'extreme'.
        alpha: Dirichlet concentration parameter.
        classes_per_client: Classes per client for extreme non-IID.
        seed: Random seed.

    Returns:
        Dict mapping client_id -> Subset.
    """
    if partition_type == "iid":
        return iid_split(dataset, num_clients, seed=seed)
    elif partition_type == "dirichlet":
        return dirichlet_split(dataset, num_clients, alpha=alpha, seed=seed)
    elif partition_type == "extreme":
        return extreme_non_iid_split(
            dataset, num_clients, classes_per_client=classes_per_client, seed=seed
        )
    else:
        raise ValueError(f"Unknown partition type: {partition_type}")


def create_clients(
    client_datasets: Dict[int, Subset],
    model_fn,
    algorithm: str,
    batch_size: int,
    device: str,
    mu: float = 0.01,
) -> List:
    """
    Create client objects for the specified algorithm.

    Args:
        client_datasets: Dict mapping client_id -> Subset.
        model_fn: Function that returns a fresh model instance.
        algorithm: 'fedavg' or 'fedprox'.
        batch_size: Local batch size.
        device: Device string.
        mu: FedProx proximal term parameter.

    Returns:
        List of client objects.
    """
    clients = []
    for client_id, subset in client_datasets.items():
        model = model_fn()
        dataloader = DataLoader(subset, batch_size=batch_size, shuffle=True)

        if algorithm == "fedprox":
            client = FedProxClient(
                client_id=client_id,
                model=model,
                dataloader=dataloader,
                device=device,
                mu=mu,
            )
        else:
            client = FedAvgClient(
                client_id=client_id,
                model=model,
                dataloader=dataloader,
                device=device,
            )
        clients.append(client)

    return clients


def create_server(
    model_fn,
    clients: List,
    algorithm: str,
    device: str,
    mu: float = 0.01,
):
    """
    Create server orchestrator for the specified algorithm.

    Args:
        model_fn: Function that returns a fresh model instance.
        clients: List of client objects.
        algorithm: 'fedavg' or 'fedprox'.
        device: Device string.
        mu: FedProx proximal term parameter.

    Returns:
        Server instance.
    """
    global_model = model_fn()

    if algorithm == "fedprox":
        server = FedProxServer(
            model=global_model,
            clients=clients,
            device=device,
            mu=mu,
        )
    else:
        server = FedAvgServer(
            model=global_model,
            clients=clients,
            device=device,
        )

    return server


def run_simulation(
    dataset_name: str = "mnist",
    algorithm: str = "fedavg",
    num_clients: int = 10,
    client_fraction: float = 1.0,
    rounds: int = 100,
    local_epochs: int = 5,
    batch_size: int = 64,
    lr: float = 0.01,
    partition_type: str = "iid",
    alpha: float = 0.5,
    classes_per_client: int = 2,
    mu: float = 0.01,
    seed: int = 42,
    device: str = "cpu",
    output_dir: str = "output",
    data_dir: str = "./data",
    log_interval: int = 10,
    use_tensorboard: bool = False,
    use_wandb: bool = False,
    **kwargs,
) -> Dict:
    """
    Run a full federated learning simulation.

    Args:
        dataset_name: 'mnist' or 'cifar10'.
        algorithm: 'fedavg' or 'fedprox'.
        num_clients: Number of clients.
        client_fraction: Fraction of clients sampled per round.
        rounds: Number of communication rounds.
        local_epochs: Local training epochs per round.
        batch_size: Local batch size.
        lr: Client learning rate.
        partition_type: 'iid', 'dirichlet', or 'extreme'.
        alpha: Dirichlet alpha (lower = more non-IID).
        classes_per_client: For extreme non-IID.
        mu: FedProx proximal term.
        seed: Random seed.
        device: 'cpu' or 'cuda'.
        output_dir: Output directory for plots/logs.
        data_dir: Dataset storage directory.
        log_interval: Rounds between evaluation logs.
        use_tensorboard: Enable TensorBoard logging.
        use_wandb: Enable Weights & Biases logging.

    Returns:
        Dict with server metrics.
    """
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    # Resolve device
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        device = "cpu"
    logger.info(f"Using device: {device}")

    # Set random seeds
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Load dataset
    logger.info(f"Loading dataset: {dataset_name}")
    train_dataset, test_dataset, num_classes, input_channels = get_dataset(
        dataset_name, data_dir=data_dir
    )
    logger.info(
        f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}"
    )

    # Partition data
    logger.info(
        f"Partitioning data: type={partition_type}, clients={num_clients}, alpha={alpha}"
    )
    client_datasets = partition_data(
        train_dataset,
        num_clients,
        partition_type=partition_type,
        alpha=alpha,
        classes_per_client=classes_per_client,
        seed=seed,
    )
    logger.info(f"Created {len(client_datasets)} client datasets")

    # Log distribution stats
    stats = get_data_distribution_stats(client_datasets, num_classes)
    logger.info(
        f"Distribution stats: mean samples/client={stats['mean_samples_per_client']:.1f}, "
        f"mean entropy={stats['mean_entropy']:.3f}"
    )

    # Create model function
    if dataset_name == "mnist":
        model_fn = CNNMNIST
    else:
        model_fn = CNNCIFAR

    # Create clients
    logger.info(f"Creating {algorithm} clients (batch_size={batch_size})")
    clients = create_clients(
        client_datasets, model_fn, algorithm, batch_size, device, mu=mu
    )

    # Create server
    logger.info(f"Creating {algorithm} server")
    server = create_server(model_fn, clients, algorithm, device, mu=mu)

    # Test dataloader
    test_loader = DataLoader(
        test_dataset, batch_size=256, shuffle=False
    )

    # Visualizer
    visualizer = FLVisualizer(output_dir=output_dir)

    # Set up TensorBoard
    writer = None
    if use_tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=os.path.join(output_dir, "tensorboard"))
        logger.info("TensorBoard logging enabled")

    # Set up wandb
    wandb_run = None
    if use_wandb:
        try:
            import wandb as wandb_lib
            wandb_run = wandb_lib.init(
                project="federated-learning",
                config={
                    "dataset": dataset_name,
                    "algorithm": algorithm,
                    "clients": num_clients,
                    "fraction": client_fraction,
                    "rounds": rounds,
                    "local_epochs": local_epochs,
                    "batch_size": batch_size,
                    "lr": lr,
                    "partition": partition_type,
                    "alpha": alpha,
                    "mu": mu,
                },
                reinit=True,
            )
            logger.info("Weights & Biases logging enabled")
        except Exception as e:
            logger.warning(f"Failed to init wandb: {e}")
            wandb_run = None

    # Training loop
    logger.info(f"Starting {algorithm} training for {rounds} rounds")
    start_time = time.time()

    for r in range(1, rounds + 1):
        # Train round
        server.train_round(
            local_epochs=local_epochs,
            lr=lr,
            client_fraction=client_fraction,
        )

        # Evaluate
        eval_results = server.evaluate(test_loader)

        # Log
        if r == 1 or r % log_interval == 0 or r == rounds:
            elapsed = time.time() - start_time
            logger.info(
                f"Round {r:4d}/{rounds} | "
                f"Loss: {eval_results['loss']:.4f} | "
                f"Acc: {eval_results['accuracy']:.4f} | "
                f"Clients: {server.metrics['client_count'][-1]} | "
                f"Time: {elapsed:.1f}s"
            )

        # TensorBoard
        if writer is not None:
            writer.add_scalar("Loss/train", eval_results["loss"], r)
            writer.add_scalar("Accuracy/test", eval_results["accuracy"], r)
            writer.add_scalar("Clients/round", server.metrics["client_count"][-1], r)

        # WandB
        if wandb_run is not None:
            try:
                import wandb as wandb_lib
                wandb_lib.log({
                    "round": r,
                    "loss": eval_results["loss"],
                    "accuracy": eval_results["accuracy"],
                    "clients": server.metrics["client_count"][-1],
                })
            except Exception:
                pass

    total_time = time.time() - start_time
    logger.info(f"Training completed in {total_time:.1f}s ({total_time/rounds:.2f}s/round)")

    # Generate plots
    logger.info("Generating visualizations...")
    visualizer.plot_training_curves(
        server.metrics,
        title=f"{algorithm.upper()} on {dataset_name.upper()} ({partition_type})",
        save_name=f"{algorithm}_{dataset_name}_training_curves.png",
    )

    visualizer.plot_convergence_comparison(
        {algorithm: server.metrics},
        save_name=f"{algorithm}_{dataset_name}_convergence.png",
    )

    visualizer.plot_client_sample_distribution(
        {c.client_id: c.dataset_size for c in clients},
        save_name=f"{algorithm}_{dataset_name}_samples_per_client.png",
    )

    # Close logging
    if writer is not None:
        writer.close()
    if wandb_run is not None:
        try:
            import wandb as wandb_lib
            wandb_lib.finish()
        except Exception:
            pass

    return server.metrics


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Federated Learning Simulation"
    )
    parser.add_argument(
        "--dataset", type=str, default="mnist", choices=["mnist", "cifar10"],
        help="Dataset to use (default: mnist)"
    )
    parser.add_argument(
        "--algorithm", type=str, default="fedavg", choices=["fedavg", "fedprox"],
        help="FL algorithm (default: fedavg)"
    )
    parser.add_argument("--clients", type=int, default=10, help="Number of clients")
    parser.add_argument(
        "--frac", type=float, default=1.0,
        help="Fraction of clients sampled per round (default: 1.0)"
    )
    parser.add_argument("--rounds", type=int, default=100, help="Communication rounds")
    parser.add_argument(
        "--local-epochs", type=int, default=5,
        help="Local training epochs per round (default: 5)"
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size (default: 64)")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate (default: 0.01)")
    parser.add_argument(
        "--partition", type=str, default="iid",
        choices=["iid", "dirichlet", "extreme"],
        help="Data partition type (default: iid)"
    )
    parser.add_argument(
        "--non-iid", type=float, default=0.5,
        help="Non-IID degree via Dirichlet alpha (default: 0.5, lower = more non-IID)"
    )
    parser.add_argument(
        "--classes-per-client", type=int, default=2,
        help="Classes per client for extreme non-IID (default: 2)"
    )
    parser.add_argument(
        "--mu", type=float, default=0.01,
        help="FedProx proximal term mu (default: 0.01)"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--gpu", action="store_true", help="Use GPU if available")
    parser.add_argument(
        "--output-dir", type=str, default="output",
        help="Output directory (default: output)"
    )
    parser.add_argument(
        "--data-dir", type=str, default="./data",
        help="Data directory (default: ./data)"
    )
    parser.add_argument(
        "--log-interval", type=int, default=10,
        help="Rounds between evaluation logs (default: 10)"
    )
    parser.add_argument(
        "--tensorboard", action="store_true", help="Enable TensorBoard logging"
    )
    parser.add_argument(
        "--wandb", action="store_true", help="Enable Weights & Biases logging"
    )
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    device = "cuda" if args.gpu and torch.cuda.is_available() else "cpu"

    run_simulation(
        dataset_name=args.dataset,
        algorithm=args.algorithm,
        num_clients=args.clients,
        client_fraction=args.frac,
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        partition_type=args.partition,
        alpha=args.non_iid,
        classes_per_client=args.classes_per_client,
        mu=args.mu,
        seed=args.seed,
        device=device,
        output_dir=args.output_dir,
        data_dir=args.data_dir,
        log_interval=args.log_interval,
        use_tensorboard=args.tensorboard,
        use_wandb=args.wandb,
    )


if __name__ == "__main__":
    main()
