"""
Federated Averaging (FedAvg) algorithm implementation.

Reference: McMahan et al., "Communication-Efficient Learning of Deep Networks
from Decentralized Data", AISTATS 2017.
"""

import copy
import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)


class FedAvgClient:
    """
    Local client for FedAvg.

    Performs local SGD on the client's private dataset and returns
    model updates to the server.
    """

    def __init__(
        self,
        client_id: int,
        model: nn.Module,
        dataloader: DataLoader,
        criterion: nn.Module = nn.NLLLoss(),
        device: str = "cpu",
    ):
        self.client_id = client_id
        self.model = model
        self.dataloader = dataloader
        self.criterion = criterion
        self.device = device
        self.dataset_size = len(dataloader.dataset)  # type: ignore[arg-type]

    def train(
        self,
        global_model: nn.Module,
        local_epochs: int = 5,
        lr: float = 0.01,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
        batch_size: Optional[int] = None,
    ) -> Tuple[Dict[str, torch.Tensor], int]:
        """
        Perform local training using the global model as initialization.

        Args:
            global_model: Current global model parameters.
            local_epochs: Number of local SGD epochs.
            lr: Learning rate.
            momentum: SGD momentum.
            weight_decay: Weight decay (L2 penalty).
            batch_size: Override batch size if provided.

        Returns:
            Tuple of (state_dict of updates, dataset_size).
        """
        # Copy global model parameters to local model
        self.model.load_state_dict(global_model.state_dict())
        self.model.to(self.device)
        self.model.train()

        optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )

        dl = self.dataloader
        if batch_size is not None and batch_size != self.dataloader.batch_size:
            dl = DataLoader(
                self.dataloader.dataset,
                batch_size=batch_size,
                shuffle=True,
            )

        for epoch in range(local_epochs):
            for data, targets in dl:
                data, targets = data.to(self.device), targets.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(data)
                loss = self.criterion(outputs, targets)
                loss.backward()
                optimizer.step()

        # Return model update (difference from global) and dataset size
        return copy.deepcopy(self.model.state_dict()), self.dataset_size


class FedAvgServer:
    """
    Central server orchestrating Federated Averaging.

    Manages communication rounds, client selection, model aggregation,
    and tracks convergence metrics.
    """

    def __init__(
        self,
        model: nn.Module,
        clients: List[FedAvgClient],
        device: str = "cpu",
    ):
        self.global_model = model
        self.clients = clients
        self.device = device
        self.global_model.to(self.device)
        self.global_model.train()

        self.round = 0
        self.metrics = {
            "round": [],
            "loss": [],
            "accuracy": [],
            "client_count": [],
            "data_distribution": [],
        }

    def sample_clients(self, fraction: float = 1.0) -> List[FedAvgClient]:
        """
        Sample a random subset of clients for participation.

        Args:
            fraction: Fraction of total clients to sample (0, 1].

        Returns:
            List of selected client objects.
        """
        num_clients = max(1, int(len(self.clients) * fraction))
        # Use stable seeding based on round for reproducibility
        g = torch.Generator()
        g.manual_seed(42 + self.round)
        indices = torch.randperm(len(self.clients), generator=g)[:num_clients].tolist()
        return [self.clients[i] for i in indices]

    def aggregate(
        self,
        client_updates: List[Tuple[Dict[str, torch.Tensor], int]],
    ) -> nn.Module:
        """
        Aggregate client models using weighted averaging by dataset size.

        Args:
            client_updates: List of (state_dict, dataset_size) tuples from clients.

        Returns:
            Updated global model with averaged parameters.
        """
        total_data_points = sum(ds for _, ds in client_updates)
        if total_data_points == 0:
            logger.warning("Total data points is zero, skipping aggregation.")
            return self.global_model

        # Initialize aggregated state dict with zeros
        agg_state_dict: Dict[str, torch.Tensor] = {}
        first_state = client_updates[0][0]
        for key in first_state:
            agg_state_dict[key] = torch.zeros_like(first_state[key])

        # Weighted average
        for state_dict, dataset_size in client_updates:
            weight = dataset_size / total_data_points
            for key in agg_state_dict:
                agg_state_dict[key] += state_dict[key] * weight

        self.global_model.load_state_dict(agg_state_dict)
        return self.global_model

    def train_round(
        self,
        local_epochs: int = 5,
        lr: float = 0.01,
        client_fraction: float = 1.0,
        **kwargs,
    ) -> Dict:
        """
        Execute one round of FedAvg: sample clients, train locally, aggregate.

        Args:
            local_epochs: Number of local training epochs per client.
            lr: Client learning rate.
            client_fraction: Fraction of clients to sample.

        Returns:
            Dict with round metrics.
        """
        self.round += 1
        selected_clients = self.sample_clients(client_fraction)

        updates = []
        total_samples = 0
        for client in selected_clients:
            state_dict, ds_size = client.train(
                global_model=self.global_model,
                local_epochs=local_epochs,
                lr=lr,
                **kwargs,
            )
            updates.append((state_dict, ds_size))
            total_samples += ds_size

        self.aggregate(updates)

        metrics = {
            "round": self.round,
            "client_count": len(selected_clients),
            "total_samples": total_samples,
        }
        for k, v in self.metrics.items():
            if k != "round":
                self.metrics[k].append(metrics.get(k))
        self.metrics["round"].append(self.round)
        self.metrics["client_count"].append(len(selected_clients))

        return metrics

    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Evaluate global model on a test dataset.

        Args:
            dataloader: DataLoader for evaluation data.

        Returns:
            Dict with 'loss' and 'accuracy'.
        """
        self.global_model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, targets in dataloader:
                data, targets = data.to(self.device), targets.to(self.device)
                outputs = self.global_model(data)
                loss = nn.functional.nll_loss(outputs, targets, reduction="sum")
                total_loss += loss.item()
                preds = outputs.argmax(dim=1)
                correct += (preds == targets).sum().item()
                total += targets.size(0)

        avg_loss = total_loss / total
        accuracy = correct / total

        self.global_model.train()

        self.metrics["loss"].append(avg_loss)
        self.metrics["accuracy"].append(accuracy)

        return {"loss": avg_loss, "accuracy": accuracy}

    def get_model(self) -> nn.Module:
        """Return the current global model."""
        return self.global_model

    def get_metrics(self) -> Dict:
        """Return all tracked metrics."""
        return self.metrics

    def reset(self):
        """Reset server state for fresh training run."""
        self.round = 0
        self.metrics = {
            "round": [],
            "loss": [],
            "accuracy": [],
            "client_count": [],
            "data_distribution": [],
        }
