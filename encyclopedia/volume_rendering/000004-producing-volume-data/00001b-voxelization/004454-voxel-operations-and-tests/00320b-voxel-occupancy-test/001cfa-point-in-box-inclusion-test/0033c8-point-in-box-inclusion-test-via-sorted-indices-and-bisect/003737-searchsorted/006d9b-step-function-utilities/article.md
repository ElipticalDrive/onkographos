# Step Function Utilities
Also called: stepfun

## Overview
A set of utility functions for manipulating step functions (piecewise constant functions) defined by bin edges $t$ and values $y$, used for sampling, integration, and dilation in volume rendering contexts [S1, unofficial]. It provides operations to query values, compute inner/outer measures for loss functions, and dilate weights, building on [Searchsorted](7938-searchsorted.md) [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Inputs: Sorted bin edges $t$ (tensor of shape $[..., N]$), values $y$ (tensor of shape $[..., N-1]$), query points $tq$, weights $w$, dilation amount, and optional domain bounds [S1, unofficial].
- Outputs: Queried values, cumulative weights, dilated edges/weights, or loss values [S1, unofficial].

**Data Structures:**
- Step function defined by edges $t$ and values $y$ for bins $[t_i, t_{i+1})$ [S1, unofficial].
- Weights $w$ are assumed to sum to 1 along the last axis for integration utilities [S1, unofficial].

**Formulas:**
- Weight to PDF: $p_i = w_i / (t_{i+1} - t_i)$ [S1, unofficial].
- PDF to Weight: $w_i = p_i \times (t_{i+1} - t_i)$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def searchsorted(a, v):
    """Find indices where v should be inserted into sorted tensor a.
    Returns (idx_lo, idx_hi)."""
    v_ge_a = v[..., None, :] >= a[..., :, None]
    ins = v_ge_a.sum(dim=-1)
    idx_lo = ins - 1
    idx_hi = ins
    return idx_lo, idx_hi

def query(tq, t, y, outside_value=0):
    """Look up values of step function (t, y) at query points tq."""
    idx_lo, idx_hi = searchsorted(t, tq)
    mask = idx_lo == idx_hi
    y_gathered = torch.gather(y, -1, idx_lo.unsqueeze(-1)).squeeze(-1)
    return torch.where(mask, outside_value, y_gathered)

def inner_outer(t0, t1, y1):
    """Construct inner and outer measures."""
    cy1 = torch.cat([torch.zeros_like(y1[..., :1]), torch.cumsum(y1, dim=-1)], dim=-1)
    idx_lo, idx_hi = searchsorted(t1, t0)
    cy1_lo = torch.gather(cy1, -1, idx_lo.unsqueeze(-1)).squeeze(-1)
    cy1_hi = torch.gather(cy1, -1, idx_hi.unsqueeze(-1)).squeeze(-1)
    y0_outer = cy1_hi[..., 1:] - cy1_lo[..., :-1]
    y0_inner_diff = cy1_lo[..., 1:] - cy1_hi[..., :-1]
    mask = idx_hi[..., :-1] <= idx_lo[..., 1:]
    y0_inner = torch.where(mask, y0_inner_diff, torch.zeros_like(y0_inner_diff))
    return y0_inner, y0_outer

def lossfun_outer(t, w, t_env, w_env):
    """Computes a scaled half-quadratic loss ensuring proposal weight w is bounded by outer measure w_outer."""
    _, w_outer = inner_outer(t, t_env, w_env)
    eps = 1e-6
    diff = w - w_outer
    return (torch.clamp(diff, min=0) ** 2) / (w + eps)

def max_dilate(t, w, dilation, domain=(-float('inf'), float('inf'))):
    """Dilates step function via max-pooling."""
    t0 = t[..., :-1] - dilation
    t1 = t[..., 1:] + dilation
    t_concat = torch.cat([t, t0, t1], dim=-1)
    t_dilate, _ = torch.sort(t_concat, dim=-1)
    t_dilate = torch.clamp(t_dilate, min=domain[0], max=domain[1])
    mask = (t_dilate[..., None, :] >= t0[..., None, :]) & (t_dilate[..., None, :] < t1[..., None, :])
    w_dilate = torch.where(mask, w[..., None, :], -float('inf')).max(dim=-1).values
    return t_dilate, w_dilate

def max_dilate_weights(t, w, dilation, domain, renormalize=False):
    """Dilates weights."""
    p = weight_to_pdf(t, w)
    t_dilate, p_dilate = max_dilate(t, p, dilation, domain)
    w_dilate = pdf_to_weight(t_dilate, p_dilate)
    if renormalize:
        w_sum = w_dilate.sum(dim=-1, keepdim=True)
        w_dilate = w_dilate / w_sum
    return w_dilate

def integrate_weights(w):
    """Computes cumulative sum of w, assuming w sums to 1 along the last axis."""
    cw = torch.cumsum(w[..., :-1], dim=-1)
    cw = torch.clamp(cw, max=1.0)
    cw0 = torch.cat([torch.zeros_like(w[..., :1]), cw, torch.ones_like(w[..., :1])], dim=-1)
    return cw0

def weight_to_pdf(t, w):
    """Converts weights w to PDF p."""
    dt = t[..., 1:] - t[..., :-1]
    dt = torch.clamp_min(dt, 1e-6)
    return w / dt

def pdf_to_weight(t, p):
    """Converts PDF p to weights w."""
    dt = t[..., 1:] - t[..., :-1]
    return p * dt
```

**Parameters:**
- `dilation`: Float, amount to dilate the step function [S1, unofficial].
- `domain`: Tuple of floats, min and max bounds for dilation [S1, unofficial].
- `renormalize`: Boolean, whether to renormalize dilated weights [S1, unofficial].
- `outside_value`: Float, value to return when query point is outside bin range [S1, unofficial].

**Edge Cases and Pitfalls:**
- Precision: Division by zero in `weight_to_pdf` if bin width is zero. Mitigated by `clamp_min(eps)` [S1, unofficial].
- Boundaries: Query points outside the range of $t$ return `outside_value` [S1, unofficial].
- Degenerate Input: Empty tensors or single-element tensors may cause shape mismatches in concatenation or gathering [G].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] rongduo/DOFGS_implementation, https://github.com/rongduo/DOFGS_implementation, fetched 2026-10-27 (unofficial)
