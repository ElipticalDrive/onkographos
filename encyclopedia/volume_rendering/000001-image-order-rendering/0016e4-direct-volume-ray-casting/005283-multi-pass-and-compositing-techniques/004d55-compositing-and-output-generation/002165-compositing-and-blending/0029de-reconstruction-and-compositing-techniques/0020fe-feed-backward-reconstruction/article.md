# Feed-Backward Reconstruction

Also called: Gather-based reconstruction, Ray-casting approach

## Overview
Feed-Backward Reconstruction is a signal processing method used in volume rendering to reconstruct a continuous signal from discrete samples by gathering contributions from neighboring input samples for each output sample [S1, unofficial]. It solves the problem of resampling discrete volume data onto a pixel grid or ray sample positions by centering the reconstruction kernel at the output location and computing a weighted average of input samples lying under that kernel [S1, unofficial]. Unlike its sibling [Feed-Forward Reconstruction](14355-feed-forward-reconstruction.md), which distributes energy from inputs to outputs, this method accesses each output sample exactly once while accessing input samples multiple times [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A sequence of discrete input samples $X_j$ indexed by $j$ [S1, unofficial].
- **Output:** A sequence of discrete output samples $A_i$ indexed by $i$ [S1, unofficial].
- **Kernel:** A reconstruction kernel function $K(d)$, such as a triangular pulse for linear interpolation [S1, unofficial].

**Data Structures:**
- `input_samples`: List of values $X_j$ [S1, unofficial].
- `output_samples`: List of values $A_i$, initialized to zero [S1, unofficial].
- `kernel`: Function or lookup table defining weights based on distance [G].

**Algorithm Steps:**
1. Initialize all output samples $A_i$ to $0$ [S1, unofficial].
2. Iterate through each output sample index $i$:
   a. Identify all input samples $X_j$ that lie within the support of the reconstruction kernel centered at output position $i$ [S1, unofficial].
   b. For each such input sample $j$:
      i. Calculate the distance $d = |pos_i - pos_j|$ [G].
      ii. Compute the kernel weight $w = K(d)$ [G].
      iii. Update the output sample: $A_i \leftarrow A_i + X_j \cdot w$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def feed_backward_reconstruction(input_samples, input_positions, output_positions, kernel_func):
    """
    Performs feed-backward reconstruction.
    Args:
        input_samples: List of float values X_j.
        input_positions: List of float positions pos_j for input samples.
        output_positions: List of float positions pos_i for output samples.
        kernel_func: Function K(d) returning weight for distance d.
                     # Standard triangular kernel K(d) = max(0.0, 1.0 - d) [G]
    Returns:
        List of output sample values A_i.
    """
    num_outputs = len(output_positions)
    num_inputs = len(input_samples)
    output_samples = [0.0] * num_outputs
    
    for i in range(num_outputs):
        pos_i = output_positions[i]
        for j in range(num_inputs):
            pos_j = input_positions[j]
            dist = abs(pos_i - pos_j)
            weight = kernel_func(dist)
            if weight > 0.0:
                output_samples[i] += input_samples[j] * weight
                
    return output_samples
```

**Parameters and Typical Values:**
- **Kernel Type:** Linear (triangular pulse) is common for basic reconstruction [S1, unofficial].
- **Example Calculation:** Given input samples $X_1=4, X_2=2$ and output positions $A_1, A_2$ such that the kernel centered at $A_1$ has weights $\frac{2}{3}$ at $X_1$ and $\frac{1}{3}$ at $X_2$, the result is $A_1 = \frac{2}{3}(4) + \frac{1}{3}(2) = \frac{10}{3}$ [S1, unofficial]. The second output is $A_2 = \frac{1}{3}(4) + \frac{2}{3}(2) = \frac{8}{3}$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Kernel Support Boundaries:** If an output sample falls outside the range of input samples, the accumulator remains $0$ [S1, unofficial].
- **Precision:** Not given in the sources.
- **Performance:** The total number of sample accesses depends on the kernel extent and the number of intermediate samples [S1, unofficial].

## Subtopics

### Feed-Forward Reconstruction
Feed-Forward Reconstruction is the dual approach where the reconstruction kernel is centered at each input sample, and its energy is distributed to all output samples lying under that kernel [S1, unofficial]. It initializes all output samples to zero and iterates through each input sample, adding its weighted contribution to every relevant output sample [S1, unofficial]. While both methods produce identical results, Feed-Forward accesses each input sample once and each output sample many times, whereas Feed-Backward accesses each output sample once and each input sample many times [S1, unofficial].

## Operating characteristics
**Time Complexity:**
- Naive implementation: The total number of accesses depends on the kernel extent and the number of intermediate samples [S1, unofficial].
- With spatial indexing: Accesses can be reduced by limiting the inner loop to input samples within the kernel support [G].

**Memory Complexity:**
- $O(N_{out} + N_{in})$ for storing input and output arrays [G].
- No additional large temporary buffers required if computed in-place or streamed [G].

**Measured Performance:**
- In a scenario with 4 input samples and 13 output samples using linear reconstruction, Feed-Backward requires 39 sample accesses (2 input accesses per output $\times$ 13 outputs + 13 output writes) [S1, unofficial].
- Feed-Forward in the same scenario requires 24 sample accesses (5 output accesses per input $\times$ 4 inputs + 4 input reads) [S1, unofficial].

**Strengths and Limitations:**
- **Strengths:** Predictable memory access pattern for outputs; suitable for hardware acceleration where gather operations are supported; avoids write conflicts in parallel implementations [G].
- **Limitations:** Can be slower than Feed-Forward if the number of inputs is small and outputs are large, due to repeated input lookups [G].

**When to Use:**
- Use when output positions are fixed and known (e.g., pixel grid in ray casting) [G].
- Use when input data is large and caching input samples is feasible [G].

**When Not to Use:**
- Avoid if the number of output samples is extremely large compared to inputs and memory bandwidth is a bottleneck, as Feed-Forward may be more efficient [G].

## Background
Feed-Backward Reconstruction is a fundamental technique in computer graphics for signal resampling [S1, unofficial]. It is based on the principle of convolution where the kernel is applied to the input signal to produce the output [S1, unofficial]. The method is widely used in direct volume ray casting for reconstructing continuous volume data from discrete voxel samples [S1, unofficial]. The approach is discussed in the context of parallel volume rendering algorithms, highlighting its efficiency in gathering data for each output pixel [S1, unofficial].

## Sources
[S1] A Parallel, Feed-Forward Volume Rendering Algorithm, https://www.cs.unc.edu/techreports/91-029.pdf, fetched 2026-10-27 (unofficial)
