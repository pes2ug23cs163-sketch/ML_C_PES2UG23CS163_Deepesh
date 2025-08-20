# lab.py pes2ug23cs163

import torch

def _entropy_from_labels(labels: torch.Tensor) -> float:
    if labels.numel() == 0:
        return 0.0
    _, counts = torch.unique(labels, return_counts=True)
    total = counts.sum().float()
    if total == 0:
        return 0.0
    probs = counts.float() / total
    probs = probs[probs > 0]
    if probs.numel() == 0:
        return 0.0
    entropy = -(probs * torch.log2(probs)).sum()
    return float(entropy.item())

def get_entropy_of_dataset(tensor: torch.Tensor):
    if tensor.numel() == 0 or tensor.dim() == 0:
        return 0.0
    if tensor.shape[0] == 0:
        return 0.0
    target_column = tensor[:, -1]
    return _entropy_from_labels(target_column)

def get_avg_info_of_attribute(tensor: torch.Tensor, attribute: int):
    if tensor.numel() == 0 or tensor.dim() == 0:
        return 0.0
    total_samples = tensor.shape[0]
    if total_samples == 0:
        return 0.0
    attribute_column = tensor[:, attribute]
    target_column = tensor[:, -1]
    unique_values = torch.unique(attribute_column)
    avg_info = 0.0
    for value in unique_values:
        mask = (attribute_column == value)
        subset_targets = target_column[mask]
        subset_size = subset_targets.numel()
        if subset_size == 0:
            continue
        weight = float(subset_size) / float(total_samples)
        subset_entropy = _entropy_from_labels(subset_targets)
        avg_info += weight * subset_entropy
    return float(avg_info)

def get_information_gain(tensor: torch.Tensor, attribute: int):
    dataset_entropy = get_entropy_of_dataset(tensor)
    avg_info = get_avg_info_of_attribute(tensor, attribute)
    information_gain = dataset_entropy - avg_info
    return float(round(information_gain, 4))

def get_selected_attribute(tensor: torch.Tensor):
    if tensor.numel() == 0 or tensor.dim() == 0:
        return ({}, 0)
    num_columns = tensor.shape[1]
    num_attributes = num_columns - 1
    if num_attributes <= 0:
        return ({}, 0)
    information_gains = {}
    for attr_idx in range(num_attributes):
        ig = get_information_gain(tensor, attr_idx)
        information_gains[attr_idx] = ig
    if not information_gains:
        return ({}, 0)
    best_attribute = max(information_gains.keys(), 
                        key=lambda k: (information_gains[k], -k))
    return information_gains, best_attribute

#pes2ug23cs163