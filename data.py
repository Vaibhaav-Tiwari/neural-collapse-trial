"""
Dataset loading and transforms for Split-CIFAR and Permuted MNIST benchmarks.
Implements task-incremental protocol with clear task boundaries.
"""

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np


def get_cifar10_transforms(train: bool = True):
    """Standard CIFAR10 augmentation and normalization."""
    if train:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.4914, 0.4822, 0.4465),
                (0.2023, 0.1994, 0.2010)
            )
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                (0.4914, 0.4822, 0.4465),
                (0.2023, 0.1994, 0.2010)
            )
        ])


def get_cifar100_transforms(train: bool = True):
    """Standard CIFAR100 augmentation and normalization."""
    if train:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.5071, 0.4867, 0.4408),
                (0.2675, 0.2565, 0.2761)
            )
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                (0.5071, 0.4867, 0.4408),
                (0.2675, 0.2565, 0.2761)
            )
        ])


def make_split_cifar10(batch_size: int = 128, num_workers: int = 4):
    """
    Create Split-CIFAR10: 5 tasks, each with 2 classes.
    Task 1: classes 0-1, Task 2: classes 2-3, ..., Task 5: classes 8-9.
    
    Returns:
        train_loaders: List of DataLoaders for train split
        test_loaders: List of DataLoaders for test split
    """
    train_set = datasets.CIFAR10(
        root="./data",
        train=True,
        download=True,
        transform=get_cifar10_transforms(train=True)
    )
    test_set = datasets.CIFAR10(
        root="./data",
        train=False,
        download=True,
        transform=get_cifar10_transforms(train=False)
    )

    class_pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
    train_loaders, test_loaders = [], []

    for classes in class_pairs:
        train_idx = [i for i, y in enumerate(train_set.targets) if y in classes]
        test_idx = [i for i, y in enumerate(test_set.targets) if y in classes]
        
        train_loaders.append(
            DataLoader(
                Subset(train_set, train_idx),
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers
            )
        )
        test_loaders.append(
            DataLoader(
                Subset(test_set, test_idx),
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers
            )
        )

    return train_loaders, test_loaders


def make_split_cifar100(batch_size: int = 128, num_workers: int = 4, tasks: int = 10):
    """
    Create Split-CIFAR100: 10 tasks with 10 classes each.
    
    Args:
        batch_size: Batch size for dataloaders
        num_workers: Number of parallel workers
        tasks: Number of tasks (default 10 for 10 classes/task)
    
    Returns:
        train_loaders: List of DataLoaders for train split
        test_loaders: List of DataLoaders for test split
    """
    train_set = datasets.CIFAR100(
        root="./data",
        train=True,
        download=True,
        transform=get_cifar100_transforms(train=True)
    )
    test_set = datasets.CIFAR100(
        root="./data",
        train=False,
        download=True,
        transform=get_cifar100_transforms(train=False)
    )

    classes_per_task = 100 // tasks
    train_loaders, test_loaders = [], []

    for task_id in range(tasks):
        start_class = task_id * classes_per_task
        end_class = start_class + classes_per_task
        class_set = list(range(start_class, end_class))
        
        train_idx = [i for i, y in enumerate(train_set.targets) if y in class_set]
        test_idx = [i for i, y in enumerate(test_set.targets) if y in class_set]
        
        train_loaders.append(
            DataLoader(
                Subset(train_set, train_idx),
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers
            )
        )
        test_loaders.append(
            DataLoader(
                Subset(test_set, test_idx),
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers
            )
        )

    return train_loaders, test_loaders


def make_permuted_mnist(num_tasks: int = 5, batch_size: int = 128, num_workers: int = 4):
    """
    Create Permuted MNIST: each task is MNIST with different pixel permutation.
    Tests whether NC-forgetting relationship holds for non-vision domains (MLP).
    
    Args:
        num_tasks: Number of permutation tasks
        batch_size: Batch size for dataloaders
        num_workers: Number of parallel workers
    
    Returns:
        train_loaders: List of DataLoaders for train split
        test_loaders: List of DataLoaders for test split
        perms: List of permutation indices for reproducibility
    """
    base_transform = transforms.ToTensor()
    
    # Load base MNIST datasets
    mnist_train = datasets.MNIST(
        "./data",
        train=True,
        download=True,
        transform=base_transform
    )
    mnist_test = datasets.MNIST(
        "./data",
        train=False,
        download=True,
        transform=base_transform
    )

    # Create random permutations
    perms = [torch.randperm(28 * 28) for _ in range(num_tasks)]
    train_loaders, test_loaders = [], []

    for perm in perms:
        def perm_transform(x, perm=perm):
            """Apply permutation to flattened image."""
            return x.view(-1)[perm].view(1, 28, 28)

        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Lambda(lambda x: perm_transform(x))
        ])
        
        mnist_perm_train = datasets.MNIST(
            "./data",
            train=True,
            download=True,
            transform=tf
        )
        mnist_perm_test = datasets.MNIST(
            "./data",
            train=False,
            download=True,
            transform=tf
        )
        
        train_loaders.append(
            DataLoader(
                mnist_perm_train,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers
            )
        )
        test_loaders.append(
            DataLoader(
                mnist_perm_test,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers
            )
        )

    return train_loaders, test_loaders, perms
