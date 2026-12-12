# Gradient Map Generation

Also called: Gradient Map Compute Shader

## Overview
Gradient Map Generation is a GPU-based compute shader pass that calculates the spatial gradient vector for every voxel in a scalar volume and stores the results in a dedicated 3D image buffer [S1, unofficial]. It precomputes gradient data to trade memory bandwidth for reduced per-ray computation during rendering [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar volume texture [S1, unofficial].
*   **Output:** A 3D gradient map image buffer [S1, unofficial].

**Data Structures:**
*   **Gradient Map:** A 3D image buffer with `rgba8_snorm` layout [S1, unofficial].
    *   Components `x`, `y`, `z`: Store the normalized gradient direction vector [S1, unofficial].
    *   Component `w`: Stores the gradient magnitude, clamped to $[0, 1]$ [S1, unofficial].

**Steps:**
1.  Get the dimensions of the gradient map image [S1, unofficial].
2.  Dispatch the compute shader such that one invocation corresponds to one voxel in the volume grid [S1, unofficial].
3.  For each invocation, compute the gradient vector using finite differences on the scalar volume values at neighboring voxels [G].
4.  Calculate the gradient magnitude by taking the length of the gradient vector, multiplying by `grad_magnitude_modifier`, and clamping the result to $[0, 1]$ [S1, unofficial].
5.  Normalize the gradient vector [S1, unofficial].
6.  Store the normalized gradient direction in the `x`, `y`, `z` components and the magnitude in the `w` component into the gradient map image at the current global invocation ID [S1, unofficial].

**Formulas:**
*   Gradient vector: $\mathbf{g} = (g_x, g_y, g_z)$, computed via central differences [G].
*   Modified magnitude: $m = \|\mathbf{g}\| \cdot \text{grad\_magnitude\_modifier}$ [S1, unofficial].
*   Clamped magnitude: $m_{\text{clamp}} = \max(0, \min(1, m))$ [S1, unofficial].
*   Normalized direction: $\mathbf{n} = \mathbf{g} / \|\mathbf{g}\|$ [S1, unofficial].

**Parameters:**
*   **`grad_magnitude_modifier`:** A scalar multiplier applied to the raw gradient magnitude before clamping [S1, unofficial]. Typical values: Not given in the sources [S1, unofficial].
*   **`reductionBlockSize`:** Defines the work group size for the compute shader, passed via a Uniform Buffer Object (UBO) [S1, unofficial]. Typical values: Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** The sources do not specify how to handle voxels on the volume boundary where neighbors are missing [S1, unofficial]. Common implementations use coordinate clamping or reflection [G].
*   **Zero Gradient:** In constant regions, the gradient magnitude is zero [G]. Normalization is undefined; a default vector (e.g., zero) must be stored [G].
*   **Precision:** Using `rgba8_snorm` limits the precision of the gradient direction and magnitude [G]. For high-accuracy applications, higher-precision layouts may be preferred, though they consume more memory [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_gradient_map(volume_data, volume_dims, grad_map, grad_magnitude_modifier):
    # volume_data: 3D array of scalar values
    # volume_dims: tuple (width, height, depth)
    # grad_map: 3D array of 4-component vectors
    # grad_magnitude_modifier: float scalar

    def clamp(val, min_val, max_val):
        return max(min_val, min(val, max_val))

    def length(v):
        return (v[0]**2 + v[1]**2 + v[2]**2)**0.5

    def normalize(v):
        l = length(v)
        if l > 1e-6:
            return (v[0]/l, v[1]/l, v[2]/l)
        return (0.0, 0.0, 0.0)

    def sample_volume(x, y, z):
        # Clamp coordinates to volume bounds to handle boundaries [G]
        x = clamp(x, 0, volume_dims[0] - 1)
        y = clamp(y, 0, volume_dims[1] - 1)
        z = clamp(z, 0, volume_dims[2] - 1)
        return volume_data[x, y, z]

    for k in range(volume_dims[2]):
        for j in range(volume_dims[1]):
            for i in range(volume_dims[0]):
                # Compute gradient vector using finite differences (unit spacing) [G]
                gx = (sample_volume(i + 1, j, k) - sample_volume(i - 1, j, k)) * 0.5
                gy = (sample_volume(i, j + 1, k) - sample_volume(i, j - 1, k)) * 0.5
                gz = (sample_volume(i, j, k + 1) - sample_volume(i, j, k - 1)) * 0.5

                gradient = (gx, gy, gz)
                magnitude = length(gradient)
                modified_magnitude = magnitude * grad_magnitude_modifier
                clamped_magnitude = clamp(modified_magnitude, 0.0, 1.0)
                normal = normalize(gradient)

                grad_map[i, j, k] = (normal[0], normal[1], normal[2], clamped_magnitude)
```

## Subtopics

### [Gradient Computation & Smoothing](3755-gradient-computation-smoothing.md)
Computes the spatial gradient field on the GPU and applies spatial smoothing to reduce high-frequency noise in normal vectors. It differs from on-the-fly calculation by precomputing and storing gradients in a texture, trading memory bandwidth for reduced per-ray computation. Chosen when the raw volume data is noisy [G].

### [Volume Gradient Computation and Light Propagation Compute Shader](3869-volume-gradient-computation-and-light-propagation-compute-sh.md)
A compute shader pass that samples a 3D volume texture, computes spatial gradients, transforms gradients between world and view spaces, and initiates a per-pixel light propagation pass across volume layers. It differs from basic generation by integrating gradient calculation with a light propagation pass. Chosen for real-time light transport in volumes [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** Not given in the sources [S1, unofficial].
*   **Strengths:** Not given in the sources [S1, unofficial].
*   **Limitations:** Not given in the sources [S1, unofficial].
*   **When to use:** Not given in the sources [S1, unofficial].
*   **When not to use:** Not given in the sources [S1, unofficial].

## Background
The method originates from GPU-based Direct Volume Rendering (DVR) pipelines that utilize compute shaders for preprocessing [S1, unofficial]. The specific implementation details are documented in the DVR_ESS_PDM project [S1, unofficial].

## Sources
[S1] CalamityMichL/DVR_ESS_PDM, https://github.com/CalamityMichL/DVR_ESS_PDM, fetched 2026-10-26 (unofficial)
