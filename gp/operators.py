"""
Protected operators for GP to avoid numerical instabilities.
GPU-accelerated with automatic CPU fallback.
"""

import numpy as np
from typing import Union, Tuple, Any
from scipy import stats
import torch

# Type alias for numeric types (scalar or array)
Numeric = Union[float, np.ndarray, torch.Tensor]

def _to_tensor(x: Numeric, device: Union[str, torch.device]) -> torch.Tensor:
    """Helper to convert input to tensor on correct device."""
    if isinstance(x, torch.Tensor):
        return x.to(device)
    return torch.tensor(x, device=device)

def protected_div(x1: Numeric, x2: Numeric) -> Numeric:
    """
    Protected division to avoid division by zero.
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if isinstance(x1, torch.Tensor): device = x1.device
    elif isinstance(x2, torch.Tensor): device = x2.device
    
    x1 = _to_tensor(x1, device)
    x2 = _to_tensor(x2, device)
    x1, x2 = x1.float(), x2.float()
    
    mask = torch.abs(x2) > 1e-6
    safe_x2 = torch.where(mask, x2, torch.ones_like(x2))
    result = torch.where(mask, x1 / safe_x2, torch.ones_like(x1))
    
    result = torch.clamp(result, -1e5, 1e5)
    return torch.nan_to_num(result, nan=1.0, posinf=1e5, neginf=-1e5)

def protected_sqrt(x: Numeric) -> Numeric:
    """
    Protected square root (returns sqrt of absolute value).
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if isinstance(x, torch.Tensor): device = x.device
    
    x = _to_tensor(x, device)
    return torch.sqrt(torch.abs(x.float()))

def protected_log(x: Numeric) -> Numeric:
    """
    Protected logarithm (log of absolute value + small constant).
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if isinstance(x, torch.Tensor): device = x.device

    x = _to_tensor(x, device)
    result = torch.log(torch.abs(x.float()) + 1e-6)
    return torch.nan_to_num(result, nan=0.0, posinf=10.0, neginf=-10.0)

def protected_exp(x: Numeric) -> Numeric:
    """
    Protected exponential (clamped to avoid overflow).
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if isinstance(x, torch.Tensor): device = x.device

    x = _to_tensor(x, device)
    x_clamped = torch.clamp(x.float(), -10, 10)
    return torch.exp(x_clamped)

def protected_pow(x1: Numeric, x2: Numeric) -> Numeric:
    """
    Protected power operation.
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if isinstance(x1, torch.Tensor): device = x1.device
    elif isinstance(x2, torch.Tensor): device = x2.device

    x1 = _to_tensor(x1, device)
    x2 = _to_tensor(x2, device)
    x1, x2 = x1.float(), x2.float()

    x2_clamped = torch.clamp(x2, -2, 2)
    result = torch.pow(torch.abs(x1) + 1e-6, x2_clamped)
    result = torch.clamp(result, -1e5, 1e5)
    return torch.nan_to_num(result, nan=1.0, posinf=1e5, neginf=-1e5)

def safe_min(x1: Numeric, x2: Numeric) -> Numeric:
    """Element-wise minimum."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if isinstance(x1, torch.Tensor): device = x1.device
    elif isinstance(x2, torch.Tensor): device = x2.device
    
    x1 = _to_tensor(x1, device)
    x2 = _to_tensor(x2, device)
    return torch.min(x1.float(), x2.float())

def safe_max(x1: Numeric, x2: Numeric) -> Numeric:
    """Element-wise maximum."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if isinstance(x1, torch.Tensor): device = x1.device
    elif isinstance(x2, torch.Tensor): device = x2.device
    
    x1 = _to_tensor(x1, device)
    x2 = _to_tensor(x2, device)
    return torch.max(x1.float(), x2.float())

def average(x1: Numeric, x2: Numeric) -> Numeric:
    """Average of two numbers."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if isinstance(x1, torch.Tensor): device = x1.device
    
    x1 = _to_tensor(x1, device)
    x2 = _to_tensor(x2, device)
    return (x1.float() + x2.float()) / 2.0

def binary_step(x: Numeric) -> Numeric:
    """
    Binary step function: 1 if x >= 0.5, else 0.
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if isinstance(x, torch.Tensor): device = x.device
    
    x = _to_tensor(x, device)
    return (x.float() >= 0.5).float()

    if isinstance(x1, torch.Tensor): device = x1.device
    elif isinstance(x2, torch.Tensor): device = x2.device

    x1 = _to_tensor(x1, device)
    x2 = _to_tensor(x2, device)
    return (x1.float() + x2.float()) / 2.0

    if isinstance(x1, torch.Tensor): device = x1.device
    elif isinstance(x2, torch.Tensor): device = x2.device

    x1 = _to_tensor(x1, device)
    x2 = _to_tensor(x2, device)
    return torch.max(x1.float(), x2.float())

def safe_abs(x: Numeric) -> Numeric:
    """Absolute value."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if isinstance(x, torch.Tensor): device = x.device
    
    x = _to_tensor(x, device)
    return torch.abs(x.float())

def if_then_else(condition: Numeric, val_if_true: Numeric, val_if_false: Numeric) -> Numeric:
    """
    Ternary operator: if condition > 0 then val_if_true else val_if_false.
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    for v in [condition, val_if_true, val_if_false]:
        if isinstance(v, torch.Tensor):
            device = v.device
            break
    
    condition = _to_tensor(condition, device)
    val_if_true = _to_tensor(val_if_true, device)
    val_if_false = _to_tensor(val_if_false, device)
    
    condition = condition.float()
    val_if_true = val_if_true.float()
    val_if_false = val_if_false.float()

    result = torch.where(condition > 0, val_if_true, val_if_false)
    result = torch.clamp(result, -1e5, 1e5)
    return torch.nan_to_num(result, nan=0.0, posinf=1e5, neginf=-1e5)

def safe_add(x1: Numeric, x2: Numeric) -> Numeric:
    """Protected addition."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if isinstance(x1, torch.Tensor): device = x1.device
    elif isinstance(x2, torch.Tensor): device = x2.device

    x1 = _to_tensor(x1, device)
    x2 = _to_tensor(x2, device)
    result = x1.float() + x2.float()
    result = torch.clamp(result, -1e5, 1e5)
    return torch.nan_to_num(result, nan=0.0, posinf=1e5, neginf=-1e5)

def safe_sub(x1: Numeric, x2: Numeric) -> Numeric:
    """Protected subtraction."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if isinstance(x1, torch.Tensor): device = x1.device
    elif isinstance(x2, torch.Tensor): device = x2.device

    x1 = _to_tensor(x1, device)
    x2 = _to_tensor(x2, device)
    result = x1.float() - x2.float()
    result = torch.clamp(result, -1e5, 1e5)
    return torch.nan_to_num(result, nan=0.0, posinf=1e5, neginf=-1e5)

def safe_mul(x1: Numeric, x2: Numeric) -> Numeric:
    """Protected multiplication."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if isinstance(x1, torch.Tensor): device = x1.device
    elif isinstance(x2, torch.Tensor): device = x2.device

    x1 = _to_tensor(x1, device)
    x2 = _to_tensor(x2, device)
    result = x1.float() * x2.float()
    result = torch.clamp(result, -1e5, 1e5)
    return torch.nan_to_num(result, nan=0.0, posinf=1e5, neginf=-1e5)

def majority_vote(*values: Any) -> Any:
    """
    Majority vote for categorical features.
    """
    if len(values) == 0:
        raise ValueError("majority_vote requires at least one input")
    
    if len(values) == 1:
        return values[0]
    
    # Check for device if any input is already a tensor
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    for v in values:
        if isinstance(v, torch.Tensor):
            device = v.device
            break
    
    tensors = []
    for v in values:
        if isinstance(v, torch.Tensor):
            tensors.append(v.to(device))
        else:
            tensors.append(torch.tensor(v, device=device))
    
    stacked = torch.stack(tensors)
    # mode returns (values, indices)
    result = torch.mode(stacked, dim=0).values
    return result
