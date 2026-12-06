# Feed-Backward Reconstruction

Also called: Gather-based reconstruction, Ray-casting approach

## Overview
Feed-Backward Reconstruction is a signal processing method used in volume rendering to reconstruct a continuous signal from discrete samples by gathering contributions from neighboring input samples for each output sample [S1, unofficial]. It solves the problem of resampling discrete volume data onto a pixel grid or ray sample positions by centering the reconstruction kernel at the output location and computing a weighted average of input samples lying under that kernel [S1, unofficial]. Unlike its sibling [Feed-Forward Reconstruction](14355-feed-forward-reconstruction.md), which distributes energy from inputs to outputs, this method accesses each output sample exactly once while accessing input samples multiple times, making it the preferred approach for ray-casting where output positions are fixed by the camera geometry [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A sequence of discrete input samples $X_j$ (where $j$ indexes the input domain, e.g., ray steps or voxel centers) [S1, unofficial].
- **Output:** A sequence of discrete output samples $A_i$ (where $i$ indexes the output domain, e.g., pixel centers or ray sample positions) [S1, unofficial].
- **Kernel:** A reconstruction kernel function $K(x)$, such as a triangular pulse (linear interpolation) [S1, unofficial].

**Data Structures:**
- `input_samples`: Array of values $X_j$ [S1, unofficial].
- `output_samples`: Array of values $A_i$, initialized to zero [S1, unofficial].
- `kernel`: Function or lookup table defining weights based on distance [G].

**Algorithm Steps:**
1. Initialize all output samples $A_i$ to $0$ [S1, unofficial].
2. Iterate through each output sample index $i$:
   a. Initialize a temporary accumulator `sum` to $0$ [S1, unofficial].
   b. Identify all input samples $X_j$ that lie within the support of the reconstruction kernel centered at output position $i$ [S1, unofficial].
   c. For each such input sample $j$:
      i. Calculate the distance $d = |pos_i - pos_j|$ [G].
      ii. Compute the kernel weight $w = K(d)$ [G].
      iii. Add the weighted contribution to the accumulator: `sum` $\leftarrow$ `sum` + $X_j \cdot w$ [S1, unofficial].
   d. Assign the final value to the output sample: $A_i = \text{sum}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def feed_backward_reconstruction(input_samples, output_positions, input_positions, kernel_func):
    """
    Performs feed-backward reconstruction.
    Args:
        input_samples: List of float values X_j.
        output_positions: List of float positions pos_i for output samples.
        input_positions: List of float positions pos_j for input samples.
        kernel_func: Function K(d) returning weight for distance d.
                     # Standard triangular kernel K(d) = max(0, 1 - d) [G]
    Returns:
        List of output sample values A_i.
    """
    num_outputs = len(output_positions)
    num_inputs = len(input_samples)
    output_samples = [0.0] * num_outputs
    
    for i in range(num_outputs):
        pos_i = output_positions[i]
        accumulator = 0.0
        
        for j in range(num_inputs):
            pos_j = input_positions[j]
            x_j = input_samples[j]
            
            dist = abs(pos_i - pos_j)
            weight = kernel_func(dist)
            
            if weight > 0.0:
                accumulator += x_j * weight
                
        output_samples[i] = accumulator
        
    return output_samples
```

**Parameters and Typical Values:**
- **Kernel Type:** Linear (triangular pulse) is common for basic reconstruction [S1, unofficial].
- **Example Calculation:** Given input samples $X_1=4, X_2=2$ and output positions $A_1, A_2$ such that the kernel centered at $A_1$ has weights $\frac{2}{3}$ at $X_1$ and $\frac{1}{3}$ at $X_2$, the result is $A_1 = \frac{2}{3}(4) + \frac{1}{3}(2) = \frac{10}{3}$ [S1, unofficial]. The second output is $A_2 = \frac{1}{3}(4) + \frac{2}{3}(2) = \frac{8}{3}$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Kernel Support Boundaries:** If an output sample falls outside the range of input samples, the accumulator remains 0 [S1, unofficial].
- **Precision:** Not given in the sources.
- **Performance:** The nested loop structure leads to $O(N_{out} \cdot N_{in})$ complexity in the naive implementation, though spatial indexing can reduce this [S1, unofficial].

## Subtopics

### Feed-Forward Reconstruction
Feed-Forward Reconstruction is the dual approach where the reconstruction kernel is centered at each input sample, and its energy is distributed to all output samples lying under that kernel [S1, unofficial]. It initializes all output samples to zero and iterates through each input sample, adding its weighted contribution to every relevant output sample [S1, unofficial]. While both methods produce identical results, Feed-Forward accesses each input sample once and each output sample many times, whereas Feed-Backward accesses each output sample once and each input sample many times [S1, unofficial].

## Operating characteristics
**Time Complexity:**
- Naive implementation: $O(N_{out} \cdot N_{in})$, where $N_{out}$ is the number of output samples and $N_{in}$ is the number of input samples within the kernel support [S1, unofficial].
- With spatial indexing (e.g., grid or tree): $O(N_{out} \cdot K)$, where $K$ is the average number of input samples per kernel support [G].

**Memory Complexity:**
- $O(N_{out} + N_{in})$ for storing input and output arrays [G].
- No additional large temporary buffers required if computed in-place or streamed [G].

**Measured Performance:**
- In a scenario with 4 input samples and 13 output samples using linear reconstruction, Feed-Backward requires 39 sample accesses (2 input accesses per output $\times$ 13 outputs + 13 output writes) [S1, unofficial].
- Feed-Forward in the same scenario requires 24 sample accesses (5 output accesses per input $\times$ 4 inputs + 4 input reads) [S1, unofficial].
- Feed-Backward is generally preferred in ray casting because the output positions (pixels/ray steps) are fixed and known in advance, allowing for efficient kernel evaluation without the need to scatter data to potentially distant memory locations [S1, unofficial].

**Strengths and Limitations:**
- **Strengths:** Predictable memory access pattern for outputs; suitable for hardware acceleration where gather operations are supported; avoids write conflicts in parallel implementations [G].
- **Limitations:** Can be slower than Feed-Forward if the number of inputs is small and outputs are large, due to repeated input lookups [G].

**When to Use:**
- Use when output positions are fixed and known (e.g., pixel grid in ray casting) [S1, unofficial].
- Use when input data is large and caching input samples is feasible [G].

**When Not to Use:**
- Avoid if the number of output samples is extremely large compared to inputs and memory bandwidth is a bottleneck, as Feed-Forward may be more efficient [G].

## Background
Feed-Backward Reconstruction is a fundamental technique in computer graphics for signal resampling. It is based on the principle of convolution where the kernel is applied to the input signal to produce the output. The method is widely used in direct volume ray casting for reconstructing continuous volume data from discrete voxel samples. The approach is discussed in the context of parallel volume rendering algorithms, highlighting its efficiency in gathering data for each output pixel [S1, unofficial].

## Sources
[S1] A Parallel, Feed-Forward Volume Rendering Algorithm, https://www.cs.unc.edu/techreports/91-029.pdf, fetched 2026-10-27 (unofficial)
