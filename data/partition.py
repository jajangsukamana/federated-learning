"""
Data partitioning utilities for federated learning simulation.

Supports IID, Non-IID (Dirichlet), and extreme Non-IID (label skew)
data partitioning strategies with visualization.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

logger = logging.getLogger(__name__)


def iid_split(
    dataset: Dataset,
    num_clients: int,
    seed: int = 42,
) -> Dict[int, Subset]:
    """
    Partition dataset into IID shards across clients.

    Each client receives an equal number of samples drawn uniformly
    from the entire dataset.

    Args:
        dataset: Full dataset to partition.
        num_clients: Number of clients.
        seed: Random seed for reproducibility.

    Returns:
        Dict mapping client_id -> Subset of data.
    """
    rng = np.random.default_rng(seed)
    total_size = len(dataset)  # type: ignore[arg-type]
    indices = np.arange(total_size)
    rng.shuffle(indices)

    # Split into equal shards
    shard_size = total_size // num_clients
    shards = np.array_split(indices, num_clients)

    client_datasets: Dict[int, Subset] = {}
    for client_id in range(num_clients):
        client_indices = shards[client_id].tolist()
        client_datasets[client_id] = Subset(dataset, client_indices)

    return client_datasets


def dirichlet_split(
    dataset: Dataset,
    num_clients: int,
    alpha: float = 0.5,
    seed: int = 42,
    min_samples: int = 10,
) -> Dict[int, Subset]:
    """
    Partition dataset using Dirichlet distribution for non-IID split.

    Each client receives a different proportion of each class,
    controlled by the concentration parameter alpha.
    Lower alpha values produce more heterogeneous (non-IID) distributions.

    Args:
        dataset: Full dataset with targets/labels available.
        num_clients: Number of clients.
        alpha: Dirichlet concentration parameter (lower = more non-IID).
        seed: Random seed.
        min_samples: Minimum samples per client.

    Returns:
        Dict mapping client_id -> Subset of data.

    Raises:
        ValueError: If dataset has no labels accessible.
    """
    rng = np.random.default_rng(seed)

    # Try to extract labels from the dataset
    labels = _get_labels(dataset)
    if labels is None:
        raise ValueError(
            "Dataset does not support label extraction. "
            "Ensure the dataset has a 'targets' attribute or "
            "use a dataset where __getitem__ returns (data, label)."
        )

    unique_classes = np.unique(labels)
    num_classes = len(unique_classes)
    n_samples = len(labels)  # type: ignore[arg-type]

    # For each class, allocate samples to clients using Dirichlet
    client_idcs: List[List[int]] = [[] for _ in range(num_clients)]

    for cls in unique_classes:
        cls_indices = np.where(labels == cls)[0]
        rng.shuffle(cls_indices)

        if len(cls_indices) < num_clients:
            # Fewer samples than clients: distribute randomly
            num_per_client = max(1, len(cls_indices) // num_clients)
            for c in range(num_clients):
                start = c * num_per_client
                end = start + num_per_client if c < num_clients - 1 else len(cls_indices)
                if start < len(cls_indices):
                    client_idcs[c].extend(cls_indices[start:end].tolist())
        else:
            # Use Dirichlet distribution
            proportions = rng.dirichlet(np.repeat(alpha, num_clients))
            # Convert proportions to actual counts
            counts = (proportions * len(cls_indices)).astype(int)
            # Adjust to match exactly
            diff = len(cls_indices) - counts.sum()
            if diff > 0:
                counts[:diff] += 1
            elif diff < 0:
                idx = np.argmax(counts)
                counts[idx] += diff

            # Assign indices
            start = 0
            for c in range(num_clients):
                end = start + counts[c]
                if end > len(cls_indices):
                    end = len(cls_indices)
                if start < end:
                    client_idcs[c].extend(cls_indices[start:end].tolist())
                start = end

    # Filter out clients with fewer than min_samples
    client_datasets: Dict[int, Subset] = {}
    for client_id in range(num_clients):
        if len(client_idcs[client_id]) >= min_samples:
            client_datasets[client_id] = Subset(dataset, client_idcs[client_id])
        else:
            # Give at least min_samples from random selection
            indices = rng.choice(n_samples, min_samples, replace=False).tolist()
            client_datasets[client_id] = Subset(dataset, indices)

    return client_datasets


def extreme_non_iid_split(
    dataset: Dataset,
    num_clients: int,
    classes_per_client: int = 2,
    seed: int = 42,
    min_samples: int = 10,
) -> Dict[int, Subset]:
    """
    Extreme non-IID partitioning where each client only sees
    a limited number of classes (label skew).

    Args:
        dataset: Full dataset.
        num_clients: Number of clients.
        classes_per_client: Number of unique classes per client (>= 1).
        seed: Random seed.
        min_samples: Minimum samples per client.

    Returns:
        Dict mapping client_id -> Subset of data.
    """
    rng = np.random.default_rng(seed)

    labels = _get_labels(dataset)
    if labels is None:
        raise ValueError("Dataset does not support label extraction.")

    unique_classes = np.unique(labels)
    num_classes = len(unique_classes)

    # Assign each class to a subset of clients
    class_to_clients: Dict[int, List[int]] = {}
    for cls in unique_classes:
        # Each class is assigned to a random subset of clients
        num_assigned = max(1, int(np.ceil(num_clients * classes_per_client / num_classes)))
        assigned = rng.choice(num_clients, size=min(num_assigned, num_clients), replace=False).tolist()
        class_to_clients[int(cls)] = assigned

    client_idcs: List[List[int]] = [[] for _ in range(num_clients)]

    for cls in unique_classes:
        cls_indices = np.where(labels == cls)[0]
        rng.shuffle(cls_indices)

        target_clients = class_to_clients[int(cls)]
        if len(target_clients) == 0:
            continue

        # Split this class's samples among its assigned clients
        splits = np.array_split(cls_indices, len(target_clients))
        for i, cid in enumerate(target_clients):
            if i < len(splits):
                client_idcs[cid].extend(splits[i].tolist())

    # Ensure minimum samples per client
    client_datasets: Dict[int, Subset] = {}
    for client_id in range(num_clients):
        if len(client_idcs[client_id]) < min_samples:
            indices = rng.choice(
                len(labels), min_samples, replace=False  # type: ignore[arg-type]
            ).tolist()
            client_datasets[client_id] = Subset(dataset, indices)
        else:
            client_datasets[client_id] = Subset(dataset, client_idcs[client_id])

    return client_datasets


def _get_labels(dataset: Dataset) -> Optional[np.ndarray]:
    """
    Extract labels from a dataset.

    Supports datasets with 'targets' attribute (common in torchvision
    datasets) or datasets where __getitem__ returns (data, target).
    """
    if hasattr(dataset, "targets"):
        targets = dataset.targets
        if isinstance(targets, torch.Tensor):
            return targets.numpy()
        return np.array(targets)

    # Try to extract labels via iteration (slow but works for any dataset)
    try:
        labels = []
        for i in range(min(len(dataset), 50000)):  # type: ignore[arg-type]
            _, label = dataset[i]
            labels.append(label)
        return np.array(labels)
    except (TypeError, ValueError, IndexError):
        return None


def visualize_distribution(
    client_datasets: Dict[int, Subset],
    num_classes: int,
    save_path: Optional[str] = None,
    title: str = "Data Distribution Across Clients",
):
    """
    Visualize the data distribution across clients.

    Creates a heatmap showing class counts per client.

    Args:
        client_datasets: Dict mapping client_id -> Subset.
        num_classes: Number of classes in the dataset.
        save_path: Path to save the figure (optional).
        title: Plot title.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    try:
        labels_global = _get_labels(next(iter(client_datasets.values())).dataset)  # type: ignore[union-attr]
    except (StopIteration, AttributeError):
        labels_global = None

    num_clients = len(client_datasets)
    distribution = np.zeros((num_clients, num_classes))

    for client_id, subset in sorted(client_datasets.items()):
        client_labels = []
        for i in range(len(subset)):  # type: ignore[arg-type]
            _, label = subset[i]
            client_labels.append(label)
        counts = np.bincount(client_labels, minlength=num_classes)
        distribution[client_id] = counts

    plt.figure(figsize=(12, 8))
    sns.heatmap(
        distribution,
        annot=True,
        fmt=".0f",
        cmap="YlOrRd",
        xticklabels=[f"C{i}" for i in range(num_classes)],
        yticklabels=[f"Client {i}" for i in range(num_clients)],
        cbar_kws={"label": "Sample Count"},
    )
    plt.xlabel("Class")
    plt.ylabel("Client")
    plt.title(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Distribution plot saved to {save_path}")
    else:
        plt.show()


def get_data_distribution_stats(
    client_datasets: Dict[int, Subset],
    num_classes: int,
) -> Dict:
    """
    Compute statistics about data distribution across clients.

    Args:
        client_datasets: Dict mapping client_id -> Subset.
        num_classes: Number of classes.

    Returns:
        Dict with distribution statistics.
    """
    distribution = np.zeros((len(client_datasets), num_classes))
    for client_id, subset in client_datasets.items():
        client_labels = []
        for i in range(len(subset)):  # type: ignore[arg-type]
            _, label = subset[i]
            client_labels.append(label)
        counts = np.bincount(client_labels, minlength=num_classes)
        distribution[client_id] = counts

    # Compute per-client entropy (higher = more balanced)
    from scipy.stats import entropy

    entropies = []
    for row in distribution:
        if row.sum() > 0:
            entropies.append(entropy(row + 1e-10))
        else:
            entropies.append(0.0)

    stats = {
        "num_clients": len(client_datasets),
        "num_classes": num_classes,
        "total_samples": int(distribution.sum()),
        "mean_samples_per_client": float(distribution.sum() / len(client_datasets)),
        "std_samples_per_client": float(distribution.std()),
        "mean_entropy": float(np.mean(entropies)),
        "std_entropy": float(np.std(entropies)),
        "min_classes_per_client": int((distribution > 0).sum(axis=1).min()),
        "max_classes_per_client": int((distribution > 0).sum(axis=1).max()),
        "distribution_matrix": distribution,
    }
    return stats
