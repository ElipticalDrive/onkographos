# Splat Subsampling

Also called: Strided Splat Subsampling

## Overview
Splat Subsampling reduces the number of splats to fit within a training budget by applying strided subsampling [S1, unofficial]. It operates on a flat list of primitives without building auxiliary structures [G].

## How it works
**Inputs:**
- $V$: The full set of $N$ splats.
- $M$: The target maximum number of splats to retain (`max_splats`) [S1, unofficial].
- `stride`: The chunk size for splitting the splat array (defaults to $M$) [G].

**Outputs:**
- $V'$: A subsampled set of splats with $|V'| \le M$ [S1, unofficial].

**Steps:**
1. Calculate the step size: $S = \lceil N / M \rceil$ [S1, unofficial].
2. Partition the array $V$ into contiguous chunks of size `stride` [G].
3. Select every $S$-th chunk from the partitioned list [S1, unofficial].
4. Flatten the selected chunks into the output array $V'$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def splat_subsampling(splats: list, max_splats: int, stride: int = None) -> list:
    n = len(splats)
    if max_splats <= 0:
        return []
    if stride is None:
        stride = max_splats
    step = (n + max_splats - 1) // max_splats  # n.div_ceil(max_splats)
    chunks = [splats[i:i + stride] for i in range(0, n, stride)]
    selected_chunks = chunks[::step]
    return [splat for chunk in selected_chunks for splat in chunk]
```

**Parameters:**
- `max_splats` ($M$): Maximum number of splats to keep after subsampling [S1, unofficial].

**Edge Cases and Pitfalls:**
- If $M \ge N$, the step size becomes 1 and all chunks are selected, returning the original set [G].
- The method is deterministic and uniform; it does not evaluate splat importance, which may discard dense geometric regions [G].

## Subtopics

### [Stochastic Splat Dropout](19695-stochastic-splat-dropout.md)
A regularization technique that randomly drops splats during training loss computation to prevent over-committing to specific views, unlike the deterministic strided selection of Splat Subsampling.

## Operating characteristics
Not given in the sources.

## Background
Splat Subsampling is implemented in the Brush Gaussian splatting engine, which targets compatibility and performance on platforms including Android [S1, unofficial]. It is used to reduce the number of splats to fit within a training budget [S1, unofficial].

## Sources
[S1] Brush – A new compatible Gaussian splatting engine, https://github.com/ArthurBrussee/brush, fetched 2026-10-26 (unofficial)
