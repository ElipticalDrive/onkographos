# Splat Subsampling

Also called: Strided Splat Subsampling

## Overview
Splat Subsampling reduces the number of splats to fit within a training budget by strided subsampling [S1, unofficial]. It deterministically thins the dataset via a fixed stride, unlike [Early Splat Termination](811-early-splat-termination.md) or [Splat Size Culling](2849-splat-size-culling.md) which rely on runtime metrics or geometric bounds [G].

## How it works
**Inputs and outputs:**
- Input: A list of splats $S$ with total count $N$.
- Input: `max_splats`, the target upper bound for the number of splats to retain [S1, unofficial].
- Output: A subsampled list of splats $S'$ containing at most `max_splats` elements.

**Data structures:**
- The splats are stored in a contiguous array or vector [G]. No specific bit-packing is required for the subsampling logic itself [G].

**Steps:**
1. Calculate the step size as `n.div_ceil(max_splats)` [S1, unofficial].
2. Pick elements using `v.chunks_exact(stride).step_by(step)` [S1, unofficial].

**Parameters:**
- `max_splats`: Maximum number of splats to keep after subsampling [S1, unofficial].

**Edge cases and pitfalls:**
- If $N \le \text{max\_splats}$, the stride becomes 1 and all splats are retained [G].
- The subsampling is deterministic and uniform [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def splat_subsampling(splats: list, max_splats: int) -> list:
    n = len(splats)
    if n <= max_splats:
        return splats
    stride = step = (n + max_splats - 1) // max_splats  # n.div_ceil(max_splats) [S1, unofficial]
    # v.chunks_exact(stride).step_by(step) picks the first element of every `step`-sized chunk [S1, unofficial]
    return splats[0::stride]
```

## Subtopics

### [Stochastic Splat Dropout](19695-stochastic-splat-dropout.md)
A regularization technique applied during Stage II optimization to prevent individual Gaussian primitives from over-committing to specific training views. It randomly subsamples a fraction of splats for photometric loss while rendering the full set for mask-loss supervision, ensuring geometric consistency and forcing each splat to share the explanation of observations with its CAD-surface neighbors.

## Operating characteristics

## Background

## Sources
[S1] Brush – A new compatible Gaussian splatting engine, https://github.com/ArthurBrussee/brush, fetched 2026-10-26 (unofficial)
