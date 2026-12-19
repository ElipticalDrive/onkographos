# Scale Space Construction
Also called: Continuous Scale Space, Continuous Scale-Space Analysis, Diffusion-based Scale Space, Gaussian Scale Space, Linear Scale Space, Linear continuous scale space

## Overview
Scale Space Construction generates a continuous multi-scale representation of a volume by solving the linear diffusion equation, effectively convolving the input signal with a Gaussian kernel of varying width [S1, S2][S3, unofficial]. Unlike pyramid representations that subsample space and scale, this method provides a continuous scale parameter $t$, allowing for precise localization of features (such as Laplacian maxima) without the discretization errors inherent in discrete grid approaches [S1, S2][S3, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A continuous $N$-dimensional signal $f(\mathbf{x})$ (discretized as a volume) [S1, S2][S3, unofficial].
*   **Output:** A continuous scale-space representation $L(\mathbf{x}; t)$, computed via convolution of $f$ with a Gaussian kernel [S1, S2][S3, unofficial].

**Data Structures**
Not given in the sources. Implementation typically requires an input volume array, a continuous scale parameter $t$, and a kernel definition array [G].

**Mathematical Formulation**
The linear continuous scale space representation $L$ satisfies the diffusion equation [S1, S2][S3, unofficial]:
$$
\frac{\partial L}{\partial t} = \frac{1}{2} \nabla^2 L
$$
with the initial condition [S1, S2][S3, unofficial]:
$$
L(\mathbf{x}; 0) = f(\mathbf{x})
$$
where $\nabla^2$ is the Laplacian operator [S1, S2][S3, unofficial]. Sources [S1][S3, unofficial] state $\partial_t L = \frac{1}{2} \nabla^2 L$, while [S2] states $\frac{1}{2} \partial_t L = \nabla^2 L$ [S1, S2][S3, unofficial]. The solution is given by convolution with a Gaussian kernel $g(\mathbf{x}; t)$ [S1, S2][S3, unofficial]:
$$
L(\mathbf{x}; t) = g(\mathbf{x}, t) * f(\mathbf{x})
$$
The Gaussian kernel is defined as [S1, S2]:
$$
g(\mathbf{x}; t) = \frac{1}{2\pi t} e^{-\frac{\|\mathbf{x}\|^2}{2t}}
$$
Source [S3, unofficial] lists a normalization factor of $\frac{1}{2\sqrt{\pi t}}$ [S3, unofficial], whereas [S1, S2] use $\frac{1}{2\pi t}$ [S1, S2]. The general $N$-dimensional form $\frac{1}{(2\pi t)^{N/2}}$ is standard for volume rendering contexts [G].

**Algorithm Steps**
1.  **Define Kernel Support:** Determine the spatial extent for scale $t$ by truncating at $k\sqrt{t}$ where $k \in \{3, 4\}$ [G].
2.  **Compute Kernel Weights:** For each offset $\mathbf{d}$ in the support, compute $w(\mathbf{d}) = e^{-\frac{\|\mathbf{d}\|^2}{2t}}$ [G].
3.  **Normalize Kernel:** Compute $Z = \sum_{\mathbf{d}} w(\mathbf{d})$ and set $g(\mathbf{d}; t) = w(\mathbf{d}) / Z$ to preserve the DC component [G].
4.  **Convolve:** For each voxel $\mathbf{x}$, compute $L(\mathbf{x}; t) = \sum_{\mathbf{d}} f(\mathbf{x} - \mathbf{d}) g(\mathbf{d}; t)$ [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_gaussian_kernel(t, radius):
    """
    Computes a normalized discrete Gaussian kernel for scale t.
    :param t: Scale parameter.
    :param radius: Integer radius of the kernel support.
    :return: List of tuples (offset_vector, weight)
    """
    kernel = []
    total_weight = 0.0
    
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            for dz in range(-radius, radius + 1):
                dist_sq = dx*dx + dy*dy + dz*dz
                weight = math.exp(-dist_sq / (2.0 * t))
                kernel.append(((dx, dy, dz), weight))
                total_weight += weight
                
    normalized_kernel = []
    for (offset, w) in kernel:
        normalized_kernel.append((offset, w / total_weight))
        
    return normalized_kernel

def scale_space_construction(volume, t, padding_mode='clamp'):
    """
    Computes the scale space representation L(x; t) for a volume.
    :param volume: 3D array of scalar values f(x).
    :param t: Scale parameter.
    :param padding_mode: Boundary handling ('clamp', 'zero', 'reflect').
    :return: 3D array of smoothed values L(x; t).
    """
    if len(volume) == 0:
        return []
    
    dim_x = len(volume)
    dim_y = len(volume[0])
    dim_z = len(volume[0][0])
    
    sigma = math.sqrt(t)
    radius = int(math.ceil(3.0 * sigma))
    
    kernel = compute_gaussian_kernel(t, radius)
    
    output = [[[0.0 for _ in range(dim_z)] for _ in range(dim_y)] for _ in range(dim_x)]
    
    def get_voxel(x, y, z):
        if x < 0 or x >= dim_x or y < 0 or y >= dim_y or z < 0 or z >= dim_z:
            if padding_mode == 'zero':
                return 0.0
            elif padding_mode == 'clamp':
                cx = max(0, min(x, dim_x - 1))
                cy = max(0, min(y, dim_y - 1))
                cz = max(0, min(z, dim_z - 1))
                return volume[cx][cy][cz]
            elif padding_mode == 'reflect':
                if x < 0: x = -x - 1
                if x >= dim_x: x = 2*dim_x - x - 1
                if y < 0: y = -y - 1
                if y >= dim_y: y = 2*dim_y - y - 1
                if z < 0: z = -z - 1
                if z >= dim_z: z = 2*dim_z - z - 1
                if x < 0 or x >= dim_x or y < 0 or y >= dim_y or z < 0 or z >= dim_z:
                    return 0.0
                return volume[x][y][z]
        return volume[x][y][z]

    for x in range(dim_x):
        for y in range(dim_y):
            for z in range(dim_z):
                smoothed_value = 0.0
                for (dx, dy, dz), weight in kernel:
                    val = get_voxel(x - dx, y - dy, z - dz)
                    smoothed_value += val * weight
                output[x][y][z] = smoothed_value
                
    return output
```

**Parameters**
*   **Scale parameter $t$:** Represents the size of the Gaussian kernel and the scale of analysis [S1, S2][S3, unofficial]. Typical values depend on voxel and feature sizes; $\sqrt{t}$ often corresponds to the desired feature radius in voxel units [G].
*   **Kernel Radius:** Not given in the sources. Derived from $t$ using heuristics like $3\sqrt{t}$ to $4\sqrt{t}$ [G].

**Edge Cases and Pitfalls**
*   **Boundary Conditions:** Convolution requires values outside the volume domain. Poor handling (e.g., zero-padding) introduces artificial edges and artifacts. Clamping or reflection is preferred [G].
*   **Discrete vs. Continuous:** The theory assumes a continuous signal, but implementation is discrete [G]. Subsampling in space (as in pyramids) leads to poor localization of maxima [S1, S2][S3, unofficial].
*   **Precision:** Not given in the sources. Large $t$ requires wide support and high computational cost; floating-point precision may be lost if weights vary significantly [G].

## Subtopics

### GPU Laplacian Scale-Space Maxima Detection
Detects feature scales by finding local maxima of the Laplacian in the constructed scale space, avoiding discrete scale sampling errors [S1, S2][S3, unofficial]. Chosen when precise scale detection is required [G]. [Link](5852-gpu-laplacian-scale-space-maxima-detection.md)

### Scale Field Computation
Computes a vector field representing the direction of scale change or gradient in scale space to guide transfer function design [G]. Chosen when spatially varying scale information is needed [G]. [Link](6538-scale-field-computation.md)

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths and Limitations:** Continuous scale parameter allows precise feature size estimation and avoids subsampling artifacts [S1, S2][S3, unofficial]. Computationally expensive for large scales compared to pyramid approaches [G].
*   **When to Use:** When precise feature size estimation is critical for scale detection [S1, S2][S3, unofficial].
*   **When Not to Use:** When computational resources are severely limited and approximate feature sizes are acceptable [G].

## Background
Scale space theory was developed in the computer vision community to analyze the multi-scale nature of data [S1, S2][S3, unofficial]. The linear continuous scale space, based on the diffusion equation and Gaussian smoothing, is the canonical form, proven to be the unique linear filter satisfying axioms like linearity, isotropy, shift invariance, and non-creation of local extrema [S1, S2][S3, unofficial]. It was applied to volume rendering by Correa and Ma in their 2008 paper "Size-based Transfer Functions: A New Volume Exploration Technique" to enable automatic extraction of feature sizes for transfer function design [S1, S2][S3, unofficial].

## Sources
[S1] Size-based Transfer Functions: A New Volume Exploration Technique, http://vis.cs.ucdavis.edu/papers/correa_ma_stf_2008.pdf, fetched 2026-10-29
[S2] Size-based Transfer Functions: A New Volume Exploration Technique, http://carloscorrea.com/docs/vis08.pdf, fetched 2026-10-29
[S3] Size-based Transfer Functions: A New Volume Exploration Technique, https://www.researchgate.net/publication/23456199_Size-based_Transfer_Functions_A_New_Volume_Exploration_Technique, fetched 2026-10-30 (unofficial)
