"""
MNIST data loading and training loop utilities for Hessian eigenvalue experiments.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def get_mnist_loaders(
    batch_size: int = 128,
    data_dir: str = "./data",
    num_workers: int = 2,
    subset_size: int | None = None,
):
    """
    Returns MNIST train and test DataLoaders.

    Args:
        batch_size:   Batch size for both loaders.
        data_dir:     Where to download/cache MNIST.
        num_workers:  DataLoader workers.
        subset_size:  If set, use a random subset of the training data
                      (useful for faster Hessian computation).

    Returns:
        (train_loader, test_loader)
    """
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.1307,), std=(0.3081,)),
        ]
    )

    train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform,
    )
    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform,
    )

    if subset_size is not None and subset_size < len(train_dataset):
        indices = torch.randperm(len(train_dataset))[:subset_size].tolist()
        train_dataset = Subset(train_dataset, indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, test_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train for one epoch. Returns average loss."""
    model.train()
    total_loss = 0.0
    total_samples = 0
    criterion = nn.CrossEntropyLoss()

    for images, labels in loader:
        images, labels = images.to(device), F.one_hot(labels, 10).float().to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        total_samples += images.size(0)

    return total_loss / total_samples


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate model. Returns (loss, accuracy)."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), F.one_hot(labels, 10).float().to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item() * images.size(0)
        correct += (logits.argmax(dim=-1) == labels.argmax(dim=-1)).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


def compute_loss_on_batch(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """
    Compute cross-entropy loss on a single batch.
    Returns a scalar tensor (with grad graph intact) for Hessian computation.
    """
    logits = model(images)
    return nn.functional.cross_entropy(logits, labels)
