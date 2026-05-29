"""
FedProx algorithm implementation.

Adds a proximal term to the local objective to handle heterogeneous clients.
Reference: Li et al., "Federated Optimization in Heterogeneous Networks", MLSys 2020.
"""

import copy
import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .fed_avg import FedAvgClient, FedAvgServer

logger = logging.getLogger(__name__)


class FedProxClient(FedAvgClient):
    """
    Local client for FedProx.

    Extends FedAvg client with a proximal term that penalizes
    deviation from the global model, improving stability under
    heterogeneous (non-IID) data distributions.
    """

    def __init__(
        self,
        client_id: int,
        model: nn.Module,
        dataloader: DataLoader,
        criterion: nn.Module = nn.NLLLoss(),
        device: str = "cpu",
        mu: float = 0.01,
    ):
        super().__init__(client_id, model, dataloader, criterion, device)
        self.mu = mu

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
        Perform local training with FedProx proximal term.

        The proximal term ||w - w_global||^2 is added to the loss,
        weighted by mu/2, to keep local updates close to the global model.

        Args:
            global_model: Current global model (used as reference for proximal term).
            local_epochs: Number of local training epochs.
            lr: Learning rate.
            momentum: SGD momentum.
            weight_decay: Weight decay.
            batch_size: Override batch size if provided.

        Returns:
            Tuple of (state_dict of local model, dataset_size).
        """
        # Store global parameters for proximal term
        global_params = copy.deepcopy({k: v.detach().clone() for k, v in global_model.state_dict().items()})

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
                task_loss = self.criterion(outputs, targets)

                # FedProx proximal term: (mu/2) * ||w - w_global||^2
                prox_term = 0.0
                for name, param in self.model.named_parameters():
                    if name in global_params:
                        prox_term += torch.sum((param - global_params[name].to(self.device)) ** 2)

                loss = task_loss + (self.mu / 2.0) * prox_term
                loss.backward()
                optimizer.step()

        return copy.deepcopy(self.model.state_dict()), self.dataset_size


class FedProxServer(FedAvgServer):
    """
    Central server for FedProx.

    Uses FedProxClient instances and supports the proximal term (mu parameter).
    """

    def __init__(
        self,
        model: nn.Module,
        clients: List[FedProxClient],
        device: str = "cpu",
        mu: float = 0.01,
    ):
        # Ensure all clients are FedProxClient
        for c in clients:
            c.mu = mu
        super().__init__(model, clients, device)
        self.mu = mu

    def train_round(
        self,
        local_epochs: int = 5,
        lr: float = 0.01,
        client_fraction: float = 1.0,
        **kwargs,
    ) -> Dict:
        """
        Execute one FedProx round.

        Args:
            local_epochs: Number of local training epochs.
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
                mu=self.mu,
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
        self.metrics["round"].append(self.round)
        self.metrics["client_count"].append(len(selected_clients))

        return metrics
