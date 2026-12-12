# LiLU (Learned Implicit Local Uniformity) Constraint
## Overview
LiLU is a custom PyTorch `torch.autograd.Function` that enforces boundary conditions on input tensors by zeroing out elements less than or equal to zero in the forward pass [S1, unofficial]. It differs from standard thresholding by selectively blocking positive upstream gradients at these boundary locations during backpropagation, assuming a loss minimization context [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Input: A tensor $x$ of arbitrary shape and floating-point dtype [S1, unofficial].
- Output: A tensor $y$ of the same shape as $x$, where elements $x_i \le 0$ are replaced with $0.0$ [S1, unofficial].

**Data Structures:**
- `ctx.border`: A boolean tensor of the same shape as $x$, storing the mask where $x_i \le 0$ [S1, unofficial].
- `ctx.needs_input_grad[0]`: A boolean flag indicating if the gradient with respect to $x$ is required [S1, unofficial].

**Steps:**
1. **Forward Pass:**
   - Compute the border mask: $b = (x \le 0.0)$ [S1, unofficial].
   - Store $b$ in `ctx.border` [S1, unofficial].
   - Compute the output: $y = x \cdot \mathbb{I}(x > 0.0)$, implemented as `y = x.masked_fill(ctx.border, 0.0)` [S1, unofficial].
   - Return $y$ [S1, unofficial].
2. **Backward Pass:**
   - If `ctx.needs_input_grad[0]` is false, return `None` [S1, unofficial].
   - Compute the sign mask of the upstream gradient: $s = (g_y > 0.0)$ [S1, unofficial].
   - Retrieve the border mask $b$ from `ctx.border` [S1, unofficial].
   - Determine invalid gradient locations: $no = b \land s$ [S1, unofficial].
   - Compute the input gradient: $g_{in} = g_y \cdot \mathbb{I}(\neg no)$, implemented as `g_in = g_y.masked_fill(no, 0.0)` [S1, unofficial].
   - Return $g_{in}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

class LiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.border = x.le(0.0)
        y = x.masked_fill(ctx.border, 0.0)
        return y

    @staticmethod
    def backward(ctx, g_y: torch.Tensor) -> torch.Tensor:
        if not ctx.needs_input_grad[0]:
            return (None,)
        s = g_y > 0.0
        b = ctx.border
        no = torch.logical_and(b, s)
        g_in = g_y.masked_fill(no, 0.0)
        return (g_in,)
```

**Parameters:**
- No explicit parameters. The behavior is defined by the tensor values and the gradient flow logic [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Zero Values:** Values exactly equal to $0.0$ are treated as border elements. In the forward pass, they become $0.0$. In the backward pass, if the upstream gradient is positive, the gradient is blocked (set to $0.0$) [S1, unofficial].
- **Positive Gradients at Border:** Positive gradients at border locations are blocked. This assumes a loss minimization context where positive gradients would increase the value, potentially violating the constraint if not handled [S1, unofficial].
- **Negative Gradients at Border:** Negative gradients are allowed to pass through at border locations, allowing the optimizer to reduce the magnitude of negative values without violating the forward pass constraint [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of elements in the tensor, due to element-wise operations [G].
- **Memory Complexity:** $O(N)$ for storing the border mask in `ctx.border` [G].
- **Performance:** Measured performance on specific hardware and resolutions is not given in the sources.
- **Strengths:** Simple implementation, differentiable, enforces boundary conditions effectively in neural rendering contexts [S1, unofficial].
- **Limitations:** The gradient logic is specific to the assumption of loss minimization and the desired behavior of blocking positive gradients at the boundary. It may not be suitable for all optimization scenarios [S1, unofficial].

## Background
LiLU was introduced in the context of the ERF (Explicit Radiance Field Reconstruction From Scratch) method [S1, unofficial]. It is used to handle constraints on input tensors, particularly in the context of spherical harmonic (SH) band representations for outgoing surface radiance [S1, unofficial]. The authors note that increasing the SH band count first increases reconstruction quality, but quality decreases again starting with 4 bands, presuming optimization convergence decreases [S1, unofficial]. Quantitative comparisons against state-of-the-art implicit alternatives like MipNeRF are provided using Learned Perceptual Image Patch Similarity (LPIPS) metrics [S1, unofficial].

## Sources
[S1] ERF: Explicit Radiance Field Reconstruction From Scratch, https://arxiv.org/abs/2203.00051v1, fetched 2026-10-26 (unofficial)
