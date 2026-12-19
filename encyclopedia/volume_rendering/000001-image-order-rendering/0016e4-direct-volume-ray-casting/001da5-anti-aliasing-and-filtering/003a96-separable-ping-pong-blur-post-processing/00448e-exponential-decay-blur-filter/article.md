# Exponential Decay Blur Filter
Also called: Exponential Smoothing Blur, IIR Blur
## Overview
A simple linear blur filter that applies exponential decay smoothing along the outermost two dimensions of an input tensor [S1, unofficial]. It serves as a separable post-processing step in direct volume ray casting, distinct from fixed-kernel blurs by its infinite impulse response (IIR) nature, where the effective memory window is determined by the smoothing parameter $\alpha$ rather than a fixed spatial radius [G].
## How it works
**Inputs and Outputs:**
- Input: A tensor $X$ of shape $(..., H, W)$, typically representing rendered depth or color buffers [S1, unofficial].
- Output: A blurred tensor $Y$ of the same shape as $X$ [S1, unofficial].

**Parameters:**
- $\alpha$: Smoothing factor, $0 < \alpha \le 1$. Controls the decay rate. Not given in the sources.

**Data Structures:**
- $Y$: A mutable tensor initialized as a copy of $X$ [S1, unofficial].

**Steps:**
1. Initialize $Y \leftarrow X$ [S1, unofficial].
2. Perform a forward pass along the last dimension (width $W$):
   For $i$ from $0$ to $W-2$:
   $$Y[..., i+1] \leftarrow Y[..., i+1] + \alpha \cdot Y[..., i]$$ [S1, unofficial]
3. Perform a backward pass along the last dimension:
   For $i$ from $W-2$ down to $0$:
   $$Y[..., i] \leftarrow Y[..., i] + \alpha \cdot Y[..., i+1]$$ [S1, unofficial]
4. Perform a forward pass along the second-to-last dimension (height $H$):
   For $i$ from $0$ to $H-2$:
   $$Y[..., i+1, :] \leftarrow Y[..., i+1, :] + \alpha \cdot Y[..., i, :]$$ [S1, unofficial]
5. Perform a backward pass along the second-to-last dimension:
   For $i$ from $H-2$ down to $0$:
   $$Y[..., i, :] \leftarrow Y[..., i, :] + \alpha \cdot Y[..., i+1, :]$$ [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def exponential_decay_blur(X, alpha):
    # Copy input to output buffer
    Y = X.clone()
    
    # Forward pass along last dimension (width)
    for i in range(Y.shape[-1] - 1):
        Y[..., i + 1] += alpha * Y[..., i]
        
    # Backward pass along last dimension (width)
    for i in range(Y.shape[-1] - 2, -1, -1):
        Y[..., i] += alpha * Y[..., i + 1]
        
    # Forward pass along second-to-last dimension (height)
    for i in range(Y.shape[-2] - 1):
        Y[..., i + 1, :] += alpha * Y[..., i, :]
        
    # Backward pass along second-to-last dimension (height)
    for i in range(Y.shape[-2] - 2, -1, -1):
        Y[..., i, :] += alpha * Y[..., i + 1, :]
        
    return Y
```

**Edge Cases and Pitfalls:**
- Boundary conditions: The loops iterate up to `shape-1`, naturally handling boundaries without explicit padding checks, but values at the edges are not influenced by non-existent neighbors [G].
- Precision: Accumulation of floating-point errors may occur in very large tensors or with many iterations, though the IIR nature limits the depth of dependency compared to large FIR kernels [G].
- $\alpha$ value: If $\alpha$ is too small, the blur effect is negligible; if too large (close to 1), the filter approaches an identity or integration operation depending on normalization [G].

## Subtopics

### [Exponential Moving Average Smoothing](15247-exponential-moving-average-smoothing.md)
Exponential Moving Average (EMA) smoothing recursively estimates a signal by combining the current observation with the previous smoothed value[G]. It is distinguished from fixed-kernel blurs by its infinite impulse response, where the effective memory window is determined by the smoothing parameter $\alpha$ rather than a fixed spatial or temporal radius [G].

## Operating characteristics
**Time and Memory Complexity:**
- Time: $O(H \cdot W)$ per channel, as each element is visited a constant number of times (4 passes) [G].
- Memory: $O(H \cdot W)$ for the output buffer $Y$ [G].

**Measured Performance:**
- Not given in the sources.

**Scaling:**
- Scales linearly with resolution [G].

**Strengths and Limitations:**
- Strengths: Low memory overhead compared to large kernel blurs; simple implementation; effective for smoothing noise in depth priors or color buffers [G].
- Limitations: Not a true Gaussian blur; artifacts may appear near sharp edges due to the recursive nature; lack of normalization means amplitude may change [G].

**When to use:**
- When computational resources are limited and a lightweight smoothing effect is sufficient for anti-aliasing or noise reduction in volume rendering post-processing [G].

## Background
Not given in the sources.

## Sources
[S1] weiyithu/NerfingMVS, https://github.com/weiyithu/NerfingMVS, fetched 2026-10-27 (unofficial)
