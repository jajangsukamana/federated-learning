"""
FL Visualization Dashboard.

Provides functions to visualize federated learning training curves,
client participation, data distribution, and algorithm comparisons.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

logger = logging.getLogger(__name__)

# Style configuration
sns.set_style("whitegrid")
COLORS = sns.color_palette("husl", 8)


class FLVisualizer:
    """
    Visualizer for federated learning experiments.

    Generates plots for training curves, client participation,
    data distribution, and cross-algorithm comparisons.
    """

    def __init__(self, output_dir: str = "output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_training_curves(
        self,
        metrics: Dict,
        title: str = "Federated Learning Training",
        save_name: str = "training_curves.png",
        show: bool = False,
    ):
        """
        Plot accuracy and loss curves over communication rounds.

        Args:
            metrics: Dict with 'round', 'accuracy', 'loss' lists.
            title: Plot title.
            save_name: Filename to save.
            show: Whether to display the plot.
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        rounds = metrics.get("round", [])
        accuracy = metrics.get("accuracy", [])
        loss = metrics.get("loss", [])

        if rounds and accuracy:
            ax1.plot(rounds[:len(accuracy)], accuracy, "o-", color=COLORS[0], linewidth=2, markersize=4)
            ax1.set_xlabel("Communication Round")
            ax1.set_ylabel("Test Accuracy")
            ax1.set_title("Accuracy")
            ax1.grid(True, alpha=0.3)

        if rounds and loss:
            ax2.plot(rounds[:len(loss)], loss, "s-", color=COLORS[1], linewidth=2, markersize=4)
            ax2.set_xlabel("Communication Round")
            ax2.set_ylabel("Test Loss")
            ax2.set_title("Loss")
            ax2.grid(True, alpha=0.3)

        fig.suptitle(title, fontsize=14, fontweight="bold")
        plt.tight_layout()
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Training curves saved to {save_path}")
        if show:
            plt.show()
        plt.close()

    def plot_client_participation(
        self,
        participation_matrix: np.ndarray,
        title: str = "Client Participation Heatmap",
        save_name: str = "client_participation.png",
        show: bool = False,
    ):
        """
        Plot heatmap of client participation across rounds.

        Args:
            participation_matrix: Shape (num_rounds, num_clients) bool/int matrix.
            title: Plot title.
            save_name: Filename to save.
            show: Whether to display.
        """
        plt.figure(figsize=(12, 8))
        sns.heatmap(
            participation_matrix,
            cmap="Blues",
            cbar_kws={"label": "Participated"},
            xticklabels=[f"C{i}" for i in range(participation_matrix.shape[1])],
            yticklabels=[f"R{i}" for i in range(participation_matrix.shape[0])],
        )
        plt.xlabel("Client")
        plt.ylabel("Round")
        plt.title(title)
        plt.tight_layout()
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Participation heatmap saved to {save_path}")
        if show:
            plt.show()
        plt.close()

    def plot_data_distribution(
        self,
        distribution: np.ndarray,
        class_names: Optional[List[str]] = None,
        title: str = "Data Distribution Across Clients",
        save_name: str = "data_distribution.png",
        show: bool = False,
    ):
        """
        Plot heatmap of class distribution per client.

        Args:
            distribution: Shape (num_clients, num_classes) count matrix.
            class_names: List of class name strings.
            title: Plot title.
            save_name: Filename to save.
            show: Whether to display.
        """
        num_clients, num_classes = distribution.shape
        if class_names is None:
            class_names = [f"C{i}" for i in range(num_classes)]

        plt.figure(figsize=(14, max(6, num_clients * 0.5)))
        sns.heatmap(
            distribution,
            annot=True,
            fmt=".0f",
            cmap="YlOrRd",
            xticklabels=class_names,
            yticklabels=[f"Client {i}" for i in range(num_clients)],
            cbar_kws={"label": "Sample Count"},
        )
        plt.xlabel("Class")
        plt.ylabel("Client")
        plt.title(title)
        plt.tight_layout()
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Data distribution saved to {save_path}")
        if show:
            plt.show()
        plt.close()

    def plot_convergence_comparison(
        self,
        results: Dict[str, Dict],
        metric: str = "accuracy",
        title: str = "Algorithm Convergence Comparison",
        save_name: str = "convergence_comparison.png",
        show: bool = False,
    ):
        """
        Compare convergence curves across multiple algorithms.

        Args:
            results: Dict mapping algorithm_name -> metrics dict.
            metric: Which metric to plot ('accuracy' or 'loss').
            title: Plot title.
            save_name: Filename to save.
            show: Whether to display.
        """
        plt.figure(figsize=(10, 6))

        for i, (algo_name, metrics) in enumerate(results.items()):
            rounds = metrics.get("round", [])
            values = metrics.get(metric, [])
            if rounds and values:
                plt.plot(
                    rounds[:len(values)],
                    values,
                    "o-" if i < len(COLORS) else "-",
                    color=COLORS[i % len(COLORS)],
                    linewidth=2,
                    markersize=3,
                    label=algo_name,
                )

        plt.xlabel("Communication Round")
        plt.ylabel(metric.capitalize())
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Convergence comparison saved to {save_path}")
        if show:
            plt.show()
        plt.close()

    def plot_client_sample_distribution(
        self,
        client_sizes: Dict[int, int],
        title: str = "Samples per Client",
        save_name: str = "samples_per_client.png",
        show: bool = False,
    ):
        """
        Plot bar chart of dataset sizes per client.

        Args:
            client_sizes: Dict mapping client_id -> num_samples.
            title: Plot title.
            save_name: Filename to save.
            show: Whether to display.
        """
        clients = sorted(client_sizes.keys())
        sizes = [client_sizes[c] for c in clients]

        plt.figure(figsize=(10, 5))
        bars = plt.bar(clients, sizes, color=COLORS[0], alpha=0.7)
        plt.xlabel("Client ID")
        plt.ylabel("Number of Samples")
        plt.title(title)
        plt.xticks(clients)

        # Add value labels on bars
        for bar, size in zip(bars, sizes):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(sizes) * 0.01,
                str(size),
                ha="center",
                va="bottom",
                fontsize=8,
            )

        plt.tight_layout()
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Samples per client saved to {save_path}")
        if show:
            plt.show()
        plt.close()
