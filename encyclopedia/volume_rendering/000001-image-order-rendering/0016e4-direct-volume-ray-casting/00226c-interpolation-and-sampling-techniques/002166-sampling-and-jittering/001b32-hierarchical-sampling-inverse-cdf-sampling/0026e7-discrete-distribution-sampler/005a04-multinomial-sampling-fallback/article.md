# Multinomial Sampling Fallback

Also called: Adaptive Multinomial Sample, MultinomialSampler

## Overview
Multinomial Sampling Fallback is a discrete distribution sampling method that selects indices from a weight distribution without replacement [S2, unofficial]. It handles large-scale tensors by switching between PyTorch and NumPy implementations when the input size exceeds a threshold [S1, unofficial].

## How it works
**Inputs and Outputs:**
The method accepts `weights` as a 1D Tensor of weights for each element [S1, unofficial]. It accepts `n` as an Integer specifying the number of samples to draw [S1, unofficial]. It accepts `replacement` as a Boolean indicating whether to sample with replacement, defaulting to `True` [S1, unofficial], though implementations may use `False` for unique selection [S2, unofficial]. The method outputs a tensor of selected indices.

**Data Structures:**
The `weights` structure is a 1D PyTorch tensor that is converted to a NumPy array when the NumPy fallback is triggered [S1, unofficial]. The `indices` structure is a list or tensor of indices from which weights are drawn, as weights are extracted corresponding to provided indices in the implementation [S2, unofficial].

**Steps:**
1. Validate `n` (or `num_samples`) is a non-negative integer [S2, unofficial]. If `n` is 0, set it to the length of the weights [S2, unofficial].
2. Extract weights corresponding to the provided indices (if any) and convert them to a PyTorch tensor of type double [S2, unofficial].
3. Determine the number of elements (`num_elements`) in the weight distribution [S1, unofficial].
4. If `num_elements` exceeds $2^{24}$, normalize weights, convert to a NumPy array, sample using `np.random.choice`, convert back to a Tensor, and move to the original device [S1, unofficial].
5. Otherwise, generate samples using `torch.multinomial` with the weights, number of samples, and `replacement=False`, then yield the corresponding indices [S2, unofficial].

**Formulas:**
Normalization is calculated as $w'_i = w_i / \sum_{j} w_j$ [G].

**Parameters:**
The `weights` parameter is a 1D Tensor of weights for each element [S1, unofficial]. The `n` parameter is an Integer representing the number of samples to draw [S1, unofficial]. The `replacement` parameter is a Boolean indicating whether to sample with replacement, defaulting to `True` [S1, unofficial], but `False` is used in specific implementations for unique selection [S2, unofficial].

**Edge Cases and Pitfalls:**
Zero Weights occur when all weights are zero, causing normalization to fail, so the implementation should handle this by defaulting to a uniform distribution [G]. Device Mismatch occurs because the NumPy fallback requires moving data to CPU, which can be slow, so the final tensor must be moved back to the original device [S1, unofficial]. Precision is maintained by converting weights to `double` during normalization and sampling [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np

def multinomial_sampling_fallback(weights, indices=None, n=None, replacement=False):
    # 1. Validate n
    if n is None:
        n = len(weights)
    if not isinstance(n, int) or n < 0:
        raise ValueError("n must be a non-negative integer")
    if n == 0:
        n = len(weights)

    # 2. Extract weights if indices provided and convert to double
    if indices is not None:
        w = weights[indices].to(dtype=torch.float64)
    else:
        w = weights.to(dtype=torch.float64)

    # 3. Determine number of elements
    num_elements = len(w)
    THRESHOLD = 2**24

    # 4. Fallback to NumPy for large tensors
    if num_elements > THRESHOLD:
        w_np = w.cpu().numpy()
        w_sum = w_np.sum()
        if w_sum > 0:
            w_np = w_np / w_sum
        else:
            w_np = np.ones_like(w_np) / len(w_np)
        sampled_indices_np = np.random.choice(len(w_np), size=n, replace=replacement, p=w_np)
        return torch.from_numpy(sampled_indices_np).to(w.device)
    else:
        # 5. Native PyTorch sampling
        sampled_indices = torch.multinomial(w, num_samples=n, replacement=replacement)
        return sampled_indices
```

## Operating characteristics
Time Complexity is $O(N)$ for normalization and conversion, where $N$ is the number of elements, and sampling is $O(n)$ for $n$ samples [G]. Memory Complexity is $O(N)$ for storing weights and intermediate arrays [G]. Performance improves by triggering the fallback for $N > 2^{24}$, avoiding potential memory or performance issues in PyTorch's `multinomial` for very large tensors [S1, unofficial]. Strengths include robustness for large-scale data and compatibility with both PyTorch and NumPy ecosystems [S1, unofficial]. Limitations include device transfer overhead when using the NumPy fallback [S1, unofficial].

## Background
The method is a discrete distribution sampling utility used in rendering pipelines to handle large-scale tensor operations [S1, unofficial].

## Sources
[S1] carlinds/splatad, https://github.com/carlinds/splatad, fetched 2026-10-27 (unofficial)
[S2] pbonazzi/guassian-diffusion, https://github.com/pbonazzi/guassian-diffusion, fetched 2026-10-28 (unofficial)
