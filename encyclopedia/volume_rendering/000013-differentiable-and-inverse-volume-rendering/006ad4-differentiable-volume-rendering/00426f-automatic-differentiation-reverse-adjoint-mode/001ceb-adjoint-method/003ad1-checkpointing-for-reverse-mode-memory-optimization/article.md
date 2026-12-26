# Checkpointing for Reverse-Mode Memory Optimization

Also called: Checkpointing, Griewank checkpointing, Logarithmic checkpointing, re-evaluation from checkpoints

## Overview
Checkpointing is an optimization for reverse-mode automatic differentiation (AD) that reduces memory complexity by storing only a sparse subset of intermediate variables (checkpoints) and recomputing intervening loop segments during the backward pass [S1, S2]. It addresses the scalability issue of exhaustive storage, where memory usage scales linearly with the number of instructions or loop length, by trading increased time complexity for a significantly reduced memory footprint [S1]. Unlike custom adjoints, which exploit problem-specific traits to avoid differentiation entirely, checkpointing provides a general-purpose mechanism applicable to any traced computation [S2].

## How it works
**Inputs and Outputs:**
- Input: A primal computation consisting of $N$ sequential steps (or loop iterations) and a predefined set of checkpoint indices [S1].
- Output: Gradients with respect to the input parameters, computed with memory usage bounded by the number of stored checkpoints [S1, S2].

**Data Structures:**
- **Checkpoint Buffer:** A mapping of step indices to the complete computation state at those indices, storing only $O(\log N)$ states [S1, S2].
- **State:** The collection of all active variables (tensors, scalars) required to resume the forward computation [G].

**Algorithm:**
The method relies on a recursive strategy to recompute segments of the primal computation between checkpoints [S1, S2].

1. **Forward Pass (Checkpointing):** Execute the primal computation step-by-step [G]. At predefined indices, save the current state to the Checkpoint Buffer [S1]. To achieve optimal complexity, checkpoints are placed sporadically such that the number of saved states scales as $O(\log N)$ [S1].
2. **Backward Pass (Re-evaluation):** To compute gradients for a segment $[start, end)$, locate the largest checkpoint index $k$ within the segment [S1]. Recompute the forward computation from $start$ to $k$ to recover the state at $k$, then recursively differentiate the segment $[k, end)$ using the saved state, followed by differentiating $[start, k)$ [S1, S2]. If no checkpoint exists in the segment, split it in half and recurse [G].

**Pseudocode:**
The following Python-like pseudocode implements the recursive checkpointing strategy described by Griewank [S1]. It assumes a function `compute_step(state, step_index)` that advances the state by one step and returns the new state and local gradient contribution.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def checkpoint_backward(f, state, start, end, checkpoints, grads):
    """
    Compute gradients for the segment [start, end) using checkpointing.
    f: function(state, i) -> (new_state, local_grad)
    state: current state at `start`
    start, end: segment boundaries
    checkpoints: dict mapping index -> saved state
    grads: list to accumulate gradients
    """
    # Base case: single step
    if end - start == 1:
        new_state, grad = f(state, start)
        grads[start] += grad
        return new_state

    # Find the largest checkpoint index k in [start, end)
    k = max([idx for idx in checkpoints if start <= idx < end], default=None)

    if k is not None:
        # Recompute forward from start to k to recover state at k
        state_k = state
        for i in range(start, k):
            state_k = f(state_k, i)[0]
        # Differentiate [k, end) using saved state at k
        checkpoint_backward(f, checkpoints[k], k, end, checkpoints, grads)
        # Differentiate [start, k) using recomputed state at k
        checkpoint_backward(f, state, start, k, checkpoints, grads)
    else:
        # No checkpoint in segment: split in half (standard recursive strategy) [G]
        mid = (start + end) // 2
        state_mid = state
        for i in range(start, mid):
            state_mid = f(state_mid, i)[0]
        checkpoint_backward(f, state_mid, mid, end, checkpoints, grads)
        checkpoint_backward(f, state, start, mid, checkpoints, grads)
```

**Parameters:**
- **Checkpoint Interval:** The frequency of saving checkpoints determines the trade-off [S1]. Saving $O(\log N)$ checkpoints yields $O(\log N)$ memory and $O(N \log N)$ time complexity [S1].
- **Segment Size:** The maximum size of a segment before a checkpoint is required. Not given in the sources.
- **Memory vs. Time:** The trade-off is strict [S1]. Reducing checkpoints further increases time complexity beyond $O(N \log N)$ [S1].

**Edge Cases and Pitfalls:**
- **Parallelism:** In rendering, most parallelism occurs in independent `for` loops, allowing reverse-mode differentiation to be applied directly to parallel threads without race conditions [S1].

## Subtopics

### [Halide Scheduling for Gradient Kernels](20421-halide-scheduling-for-gradient-kernels.md)
Halide Scheduling for Gradient Kernels is a heuristic-based scheduling strategy for reverse-mode automatic differentiation programs on GPUs. It splits the gradient computation into multiple smaller kernels to maximize register utilization and minimize memory I/O, explicitly managing the trade-off between register spilling and checkpoint storage overhead.

### Custom Adjoint Method
Custom Adjoint Method refers to differentiation techniques that exploit problem-specific traits to reduce storage and reevaluation overheads, generally preferable to checkpointing when available [S2]. For Newton's method, it uses the implicit function theorem to provide the answer directly from the iteration's fixed point instead of differentiating through all steps [S2]. For ordinary differential equations, it reverses time to obtain an efficient adjoint [S2].

### Checkpointing via JIT Layer
Checkpointing via JIT Layer is a checkpointing mechanism that arises naturally from the combined AD/JIT system without intentional implementation effort [S2]. The JIT layer recomputes intermediate steps and temporaries from the last evaluation point [S2]. When `dr.backward(data)` is called, the AD layer references intermediate steps produced by `f`, which the JIT layer recomputes from the last `dr.eval` checkpoint [S2]. A pitfall is that checkpointing is not ideal for PBDR (Path Replay Backpropagation) workloads due to the large size of even a small number of checkpoints [S2].

## Operating characteristics
- **Time Complexity:** $O(N \log N)$, where $N$ is the loop length or number of operations [S1, S2].
- **Memory Complexity:** $O(\log N)$, achieved by checkpointing $O(\log N)$ times [S1]. This is a significant reduction from the $O(N)$ memory complexity of standard reverse-mode AD [S1].
- **Measured Performance:** Not given in the sources [S1].
- **Scaling:** The method scales well with increasing loop length $N$ in terms of memory, as the memory footprint grows logarithmically [S1].
- **Strengths:** Enables differentiation of very long loops or large computations that would otherwise exceed memory limits [S2].
- **Limitations:** Increased computational overhead due to re-evaluation [S1]. Not ideal for workloads with large checkpoint sizes, such as PBDR [S2].
- **When to use:** When memory is the bottleneck and custom adjoints are unavailable [S2].
- **When not to use:** When custom adjoints are available (e.g., Radiative Backpropagation) or when checkpoint sizes are prohibitively large [S2].

## Background
Checkpointing for reverse-mode automatic differentiation was introduced by Andreas Griewank in 1992 [S1]. The technique addresses the "age-old question" of how to manage intermediate state in reversed program references, where exhaustive storage does not scale due to the terabytes of intermediate state generated per second by modern processors [S2]. The concept of storing state at sparse checkpoints and recovering it via re-evaluation was previously noted by Volin and Ostrovskii in 1985 [S2]. Automatic recursive usage of this pattern was shown to reduce storage and runtime overheads to a factor of $O(\log t)$ for a program with $t$ operations by Siskind and Pearlmutter in 2018 [S2]. In the context of differentiable rendering, checkpointing is used to differentiate SIMD-based rendering programs where parallelism is independent, allowing reverse-mode differentiation to be applied to parallel for loops [S1].

## Sources
[S1] Physics-based differentiable rendering, https://doi.org/10.1145/3388769.3407454, fetched 2026-10-29
[S2] DR.JIT, https://doi.org/10.1145/3528223.3530099, fetched 2026-10-26
