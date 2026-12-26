# GPU-based Voxel Query via Conditional Histogram Computation

Also called: Conditional Histogram Voxel Query, Joint Conditional Histogram Computation

## Overview
This method accelerates voxel query in multivariate volumes by computing joint conditional histograms via GPU volume traversal, avoiding the high overhead of spatial hierarchy structures like octrees for data with uniformly high variance [S1, unofficial]. It differs from methods relying on spatial hierarchy structures by projecting multivariate attribute correlations into 2D histogram bins to enable efficient statistical querying rather than direct spatial access [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A multivariate volume with $N$ attributes [S1, unofficial].
- Input: An $N$-dimensional Transfer Function (TF) acting as a boolean condition [S1, unofficial].
- Output: A set of $N-1$ joint conditional histograms stored as a 2D texture array [S1, unofficial].

**Data Structures:**
- **Conditional Histograms:** Stored aggregately as a 2D texture array with $N-1$ slices [S1, unofficial]. Each slice corresponds to a pair of adjacent attributes $(Y_i, Y_{i+1})$ [S1, unofficial].
- **Voxel Attributes:** For a voxel $v_X$ at position $X$, attributes are denoted $Y_1, Y_2, \dots, Y_N$ [S1, unofficial]. Let $y_i$ denote the value of attribute $Y_i$ for voxel $v_X$ [S1, unofficial].

**Steps:**
1. **Evaluate TF:** For every voxel $v_X$ in the volume, evaluate the $N$-dimensional Transfer Function $\text{TF}(y_1, \dots, y_N)$ [S1, unofficial].
2. **Filter:** Identify voxels where the opacity component of the TF result is positive: $\text{TF}(y_1, \dots, y_N).a > 0$ [S1, unofficial].
3. **Map to Bins:** For each qualifying voxel, map its attribute values to bins in the conditional histogram space. Specifically, generate pairs $(y_i, y_{i+1})$ for $i = 1$ to $N-1$ [S1, unofficial]. These pairs correspond to bins in the joint conditional histograms $jch(Y_1, Y_2), jch(Y_2, Y_3), \dots, jch(Y_{N-1}, Y_N)$ [S1, unofficial].
4. **Accumulate:** Increment the count at the corresponding bins in the 2D texture array [S1, unofficial].

**Formulas:**
For a voxel $v_X$ with attributes $Y_1, \dots, Y_N$ and values $y_1, \dots, y_N$, if $\text{TF}(y_1, \dots, y_N).a > 0$, the voxel contributes to the bins:
$$ \{(y_1, y_2), (y_2, y_3), \dots, (y_{N-1}, y_N)\} $$
These bins correspond to the histograms:
$$ jch(Y_1, Y_2), jch(Y_2, Y_3), \dots, jch(Y_{N-1}, Y_N) $$
[S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# volume: 3D array of objects with .attributes (list of N floats)
# tf: function taking N floats, returning object with .a (float)
# hist_array: 3D list of shape (BINS_X, BINS_Y, N-1), initialized to 0
# bin_map: function mapping attribute value to integer bin index [0, BINS_X-1] or [0, BINS_Y-1] [G]

def compute_conditional_histograms(volume, tf, hist_array):
    # Parallel execution over all voxels (simulated here as sequential for valid Python)
    for voxel in volume:
        # 1. Evaluate TF
        tf_result = tf(voxel.attributes)
        
        # 2. Check condition (positive opacity)
        if tf_result.a > 0:
            attrs = voxel.attributes # [y1, y2, ..., yN]
            
            # 3. Map to bins for each adjacent pair
            for i in range(len(attrs) - 1):
                y_curr = attrs[i]
                y_next = attrs[i+1]
                
                # Map values to bin indices
                bin_x = bin_map(y_curr)
                bin_y = bin_map(y_next)
                
                # 4. Increment histogram count
                # On GPU, this uses atomic_add or geometry shader ADD blending [S1, unofficial]
                hist_array[bin_x][bin_y][i] += 1
```

**Edge Cases and Pitfalls:**
- **Uniformly High Variance:** Spatial hierarchy structures (e.g., octrees) may occupy greater space than the original 3D array for such volumes due to little consolidation and overhead [S1, unofficial]. This method avoids that specific pitfall [S1, unofficial].
- **Degenerate Condition:** If the boolean function $f$ (the TF) is always true, the joint conditional histogram degenerates to an unconditional joint histogram [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of voxels $V$ and attributes $N$, specifically $O(V \cdot N)$ for the traversal and bin mapping [S1, unofficial].
- **Memory Complexity:** $O(B^2 \cdot N)$ for the histogram storage, where $B$ is the number of bins per attribute dimension [S1, unofficial].
- **Performance:** Highly parallelizable on GPU using geometry shaders with ADD blending or read-write textures with atomic operations [S1, unofficial].
- **Strengths:** Efficient for multivariate volumes where spatial hierarchies are ineffective; avoids overhead of tree structures [S1, unofficial].
- **Limitations:** Only captures correlations between adjacent attributes in the defined order ($Y_i, Y_{i+1}$); does not capture arbitrary pairwise correlations without additional histograms [S1, unofficial].

## Background
The method was proposed in a dissertation by Zhou et al. [S1, unofficial] to address the limitations of spatial hierarchy structures like octrees for multivariate volume visualization. It builds on the observation that octrees can be inefficient for data with uniformly high variance [S1, unofficial]. The approach leverages GPU parallelism to compute joint conditional histograms, which record the joint distribution of attribute values for voxels satisfying a transfer function condition [S1, unofficial].

## Sources
[S1] MULTIVARIATE TRANSFER FUNCTION DESIGN, https://www.sci.utah.edu/~lzhou/dissertation_final_zhoul.pdf, fetched 2026-10-27 (unofficial)
