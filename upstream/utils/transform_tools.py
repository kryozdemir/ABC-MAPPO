import numpy as np
import torch
from typing import Union, Tuple, Any

def to_tensor(x, *, device, dtype=torch.float32, copy=False):
    if torch.is_tensor(x):
        return x.to(device=device, dtype=dtype, non_blocking=True)













    if copy or not x.flags.writeable:
        return torch.tensor(x, device=device, dtype=dtype)
    return torch.as_tensor(x, device=device, dtype=dtype)

def flatten_first_dims(data: Union[np.ndarray, torch.Tensor], n_dims: int = 2) -> Union[np.ndarray, torch.Tensor]:
    if not isinstance(data, (np.ndarray, torch.Tensor)):
        raise TypeError(f"Expected np.ndarray or torch.Tensor, got {type(data)}")

    new_shape = (-1, *data.shape[n_dims:])
    return data.reshape(new_shape)

def unflatten_first_dim(data: Union[np.ndarray, torch.Tensor],
                       dims_to_unflatten: Tuple[int, ...]) -> Union[np.ndarray, torch.Tensor]:
    if isinstance(data, (np.ndarray, torch.Tensor)):
        return data.reshape(dims_to_unflatten + data.shape[1:])
    else:
        raise TypeError(f"Unsupported data type: {type(data)}")

def flatten_time_batch(T: int, N: int, x: torch.Tensor) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"Input must be torch tensor, got {type(x)}")

    if x.shape[0] != T or x.shape[1] != N:
        raise ValueError(f"Shape mismatch. Expected first two dims ({T}, {N}), got {x.shape[:2]}")

    return x.reshape(T * N, *x.shape[2:])
