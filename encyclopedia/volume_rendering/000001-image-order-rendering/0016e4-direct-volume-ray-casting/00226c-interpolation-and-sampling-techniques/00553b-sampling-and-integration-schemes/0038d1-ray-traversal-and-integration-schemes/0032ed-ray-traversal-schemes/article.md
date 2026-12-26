# Ray Traversal Schemes

Also called: Accumulate Projection, Average Projection, Depth Projection, Max Intensity Projection, Projection Methods, Ray Traversal -Accumulate

## Overview
Ray Traversal Schemes define how sample values (color and opacity) collected along a viewing ray are aggregated to produce a single pixel value [S1, unofficial][S2, unofficial][S5, unofficial]. They solve the problem of mapping 3D volumetric data to a 2D image by determining the final pixel color and properties through accumulation, maximization, averaging, or selection [S1, unofficial]. Unlike [Ray Marching and Discretization](2788-ray-marching-and-discretization.md), which focuses on the spatial step size and interpolation, or [Monte Carlo Path Tracing for Volume Rendering](4980-monte-carth-path-tracing-for-volume-rendering.md), which stochastically samples light transport, Ray Traversal Schemes provide deterministic aggregation strategies for the compositing phase [S1, unofficial]. They are distinct from [Pixel Intensity Evaluation with Scene Aggregates](10890-pixel-intensity-evaluation-with-scene-aggregates.md) by explicitly traversing the voxel grid along viewing rays rather than using precomputed visibility functions [S1, unofficial].

## How it works
The method operates on a ray $r$ passing through a volume [S3, unofficial]. For each step $s$ along the ray, a sample value $c_s$ (color/intensity) and an opacity $\alpha_s$ are obtained via classification and interpolation [S5, unofficial]. The aggregation depends on the specific scheme chosen [S1, unofficial][S2, unofficial].

### Data Structures
*   **Ray**: Defined by origin $O$ and direction $D$.
*   **Sample**: Tuple $(c_s, \alpha_s)$, where $c_s$ is the color/intensity value and $\alpha_s$ is the opacity at step $s$ [S5, unofficial].
*   **Accumulators**:
    *   $C$: Accumulated color (RGB vector or scalar).
    *   $\alpha$: Accumulated opacity (scalar, range $[0, 1]$).
    *   $M$: Maximum intensity (scalar).
    *   $S$: Sum of intensities.
    *   $N$: Count of samples.
    *   $I_{first}$: First intensity value.
    *   $D_{first}$: Depth of the first sample.

### General Loop
For all schemes, the ray is traced through the volume [S3, unofficial]. The loop iterates over steps $s$ from near to far (or far to near, depending on the scheme) [S2, unofficial].

### Specific Schemes

#### 1. Accumulate (Front-to-Back Compositing)
This scheme accumulates opacity while compositing colors to make transparent layers visible [S2, unofficial][S5, unofficial]. It is the standard volume rendering approach [S4, unofficial].

**Formulas:**
Initialize: $C = (0, 0, 0)$, $\alpha = 0$.
For each sample $s$ from near to far:
$$
C \leftarrow C \cdot (1 - \alpha_s) + c_s \cdot \alpha_s
$$
$$
\alpha \leftarrow \alpha + \alpha_s \cdot (1 - \alpha)
$$
Final Pixel Color: $C_{final} = C$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def accumulate_projection(samples):
    """
    samples: list of (color, opacity) tuples, ordered near to far.
    color: tuple/list of 3 floats (RGB) or single float.
    Returns: final_color (list), final_opacity (float)
    """
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_opacity = 0.0
    
    for color_s, alpha_s in samples:
        # Front-to-back compositing
        weight = alpha_s * (1.0 - accumulated_opacity)
        if isinstance(color_s, (int, float)):
            accumulated_color = [accumulated_color[i] * (1.0 - alpha_s) + color_s * weight for i in range(3)]
        else:
            accumulated_color = [accumulated_color[i] * (1.0 - alpha_s) + color_s[i] * weight for i in range(3)]
        accumulated_opacity += alpha_s * (1.0 - accumulated_opacity)
        
        # Early termination if fully opaque [S2, unofficial]
        if accumulated_opacity >= 1.0:
            break
            
    return accumulated_color, accumulated_opacity
```

#### 2. Max Intensity Projection (MIP)
Projects the maximum intensity along the ray [S2, unofficial][S5, unofficial]. Used for Magnetic Resonance Angiography to visualize high-intensity structures like blood vessels [S2, unofficial][S5, unofficial].

**Formulas:**
Initialize: $M = -\infty$.
For each sample $s$:
$$
M \leftarrow \max(M, c_s)
$$
Final Pixel Value: $M$.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def max_intensity_projection(samples):
    """
    samples: list of (color, opacity) tuples.
    Returns: max_intensity (float)
    """
    max_val = -float('inf')
    
    for color_s, alpha_s in samples:
        # MIP typically uses scalar intensity or component-wise maximum
        intensity = color_s if isinstance(color_s, (int, float)) else max(color_s)
        if intensity > max_val:
            max_val = intensity
            
    return max_val
```

#### 3. Average Intensity Projection (AVIP)
Produces an X-ray-like picture by averaging values along the ray [S2, unofficial][S3, unofficial][S5, unofficial].

**Formulas:**
Initialize: $S = 0$, $N = 0$.
For each sample $s$:
$$
S \leftarrow S + c_s
$$
$$
N \leftarrow N + 1
$$
Final Pixel Value: $C_{avg} = S / N$.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def average_intensity_projection(samples):
    """
    samples: list of (color, opacity) tuples.
    Returns: average_intensity (float)
    """
    sum_val = 0.0
    count = 0
    
    for color_s, alpha_s in samples:
        intensity = color_s if isinstance(color_s, (int, float)) else sum(color_s)
        sum_val += intensity
        count += 1
        
    return sum_val / count if count > 0 else 0.0
```

#### 4. First Intensity
Extracts iso-surfaces by stopping at the first voxel meeting a threshold [S1, unofficial][S5, unofficial].

**Formulas:**
Initialize: $I_{first} = \text{None}$, $D_{first} = \text{None}$.
For each sample $s$ from near to far:
If $c_s > \text{threshold}$:
    $I_{first} = c_s$
    $D_{first} = \text{depth}(s)$
    Break
Final Pixel Value: $I_{first}$ (or background if none found) [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def first_intensity_projection(samples, threshold, step_size):
    """
    samples: list of (color, opacity) tuples, ordered near to far.
    threshold: float, intensity threshold.
    step_size: float, distance between consecutive samples.
    Returns: first_intensity (float), depth (float)
    """
    for i, (color_s, alpha_s) in enumerate(samples):
        intensity = color_s if isinstance(color_s, (int, float)) else max(color_s)
        if intensity > threshold:
            depth = i * step_size
            return intensity, depth
            
    return None, None
```

#### 5. Depth Projection
Records the depth of the first sample meeting a condition (often used with First Intensity) [S1, unofficial].

### Parameters
*   **Threshold**: For First Intensity. Value depends on data range [S1, unofficial].
*   **Weighting Factor $k$**: Used in Adaptive Volume Integration Projection (AVIP) to boost signal intensity. Typical value: 0.31 [S6].
*   **Min Threshold**: Intensity clipping lower bound. Typical values: $0.8 \times 10^{-3}$ Jy/beam, $1.7 \times 10^{-3}$ Jy/beam [S6].

### Edge Cases and Pitfalls
*   **Early Termination**: In Accumulate, if $\alpha \ge 1.0$, remaining samples do not contribute [S2, unofficial].
*   **Precision**: Averaging over many samples can lead to precision loss if not handled carefully [S6].
*   **Order Dependency**: Accumulate is order-dependent (front-to-back or back-to-front). MIP and Average are order-independent [S2, unofficial].

## Subtopics

### [Voxel Aggregation Methods](10773-voxel-aggregation-methods.md)
Voxel aggregation methods determine the final pixel color and properties by combining voxel values along a ray cast from the camera. They solve the problem of mapping 3D volumetric data to a 2D image while maintaining differentiability with respect to the voxel inputs, enabling gradient-based optimization in differentiable rendering pipelines. Unlike sibling methods such as [Pixel Intensity Evaluation with Scene Aggregates](10890-pixel-intensity-evaluation-with-scene-aggregates.md) or [X-Ray Volume Rendering](11336-x-ray-volume-rendering.md), these methods explicitly traverse the voxel grid along viewing rays to accumulate or select values.

### [Pixel Intensity Evaluation with Scene Aggregates](10890-pixel-intensity-evaluation-with-scene-aggregates.md)
Pixel Intensity Evaluation with Scene Aggregates is a method for rendering volumetric data by integrating radiance over a pixel footprint using aggregated visibility functions to handle inter-voxel correlation and background blending without order-dependent ray marching. It differs from standard ray casting by precomputing visibility terms (Aggregated Interior Visibility and Aggregated Boundary Visibility) to approximate the complex integration of scene primitives, allowing for efficient level-of-detail rendering.

### [X-Ray Volume Rendering](11336-x-ray-volume-rendering.md)
X-Ray Volume Rendering is a direct volume rendering technique that simulates a transmission view (such as a CT scan or radiograph) by linearly accumulating or averaging voxel intensity values along a ray, rather than using alpha compositing for opacity. Unlike standard ray casting which blends colors based on transparency, this method ignores alpha for the final accumulation logic, resulting in a transparent/transmissive appearance where the final color represents the mean or sum of densities encountered. It differs from Simple Ray Casting in the accumulation step: Simple Ray Casting uses alpha compositing, while X-Ray Rendering sums the raw color samples divided by the total number of steps.

### Adaptive Volume Integration Projection (AVIP)
AVIP computes a weighted average of values along each line of sight through the spectral cube [S6]. It uses a weighting factor $k$ (typical value 0.31) to boost signal intensity, where lower values reduce saturation and reveal internal features [S6]. It employs an intensity clipping lower bound (`minThreshold`), with typical values like $0.8 \times 10^{-3}$ Jy/beam or $1.7 \times 10^{-3}$ Jy/beam [S6]. The complexity is $O(N)$ per line of sight, where $N$ is the number of sampled voxels [S6]. AVIP is slightly slower than MIP at equivalent canvas sizes and smoothing parameters [S6]. When combined with first-moment data, it informs about velocity, with the label unit being Jy beam$^{-1}$ km s$^{-1}$ [S6]. AVIP1 provides clear velocity information but is less clear about intensity variation compared to MIP0/AVIP0 [S6].

## Operating characteristics
*   **Time Complexity**: $O(N)$ per line of sight, where $N$ is the number of sampled voxels along the ray [S6]. Each voxel is visited once [S6].
*   **Memory Complexity**: Not given in the sources.
*   **Performance**: AVIP and MIP show similar frame rates, with AVIP being slightly slower due to the averaging calculation [S6]. Performance is heavily dependent on GPU memory bandwidth and caching capabilities [S6].
*   **Strengths**:
    *   **Accumulate**: Handles transparency and opacity correctly; supports early ray termination [S2, unofficial].
    *   **MIP**: Excellent for visualizing high-intensity structures (e.g., blood vessels) [S2, unofficial][S5, unofficial].
    *   **Average**: Produces X-ray-like images, useful for seeing through dense structures [S2, unofficial][S3, unofficial].
    *   **First**: Efficient for iso-surface extraction [S1, unofficial][S5, unofficial].
*   **Limitations**:
    *   **Accumulate**: Order-dependent; sensitive to transfer function design [S2, unofficial].
    *   **Average**: Blurs high-intensity features; loses depth information [S2, unofficial].
*   **When to Use**:
    *   Use **Accumulate** for general volume rendering with transparency [G].
    *   Use **MIP** for angiography or highlighting strong signals [S2, unofficial][S5, unofficial].
    *   Use **Average** for X-ray simulation or when occlusion is undesirable [S2, unofficial][S3, unofficial].
    *   Use **First** for iso-surface visualization [S5, unofficial].

## Background
Ray Traversal Schemes were developed as part of the direct volume rendering pipeline [S2, unofficial][S3, unofficial][S4, unofficial]. The Accumulate scheme is attributed to Levoy (1988) [S1, unofficial][S2, unofficial][S4, unofficial][S5, unofficial]. The First Intensity scheme is attributed to Tuy and Tuy (1984) [S1, unofficial][S5, unofficial]. These schemes are fundamental components of the Volume Rendering Pipeline, following classification and shading, and preceding the final image pixel generation [S2, unofficial][S3, unofficial][S4, unofficial].

## Sources
[S1] PPT - Direct Volume Rendering (DVR): Ray-casting PowerPoint Presentation - ID:465503, https://slideserve.com/jariath/direct-volume-rendering-dvr-ray-casting, fetched 2026-10-24 (unofficial)
[S2] Direct Volume Rendering Techniques, https://www.scribd.com/presentation/380929057/10-raycasting, fetched 2026-10-25 (unofficial)
[S3] Direct Volume Rendering (DVR): Ray-casting | PPT, https://pt.slideshare.net/slideshow/direct-volume-rendering-dvr-raycasting/265104120, fetched 2026-10-25 (unofficial)
[S4] Direct Volume Rendering (DVR): Ray-casting | PPT - SlideShare, https://www.slideshare.net/slideshow/direct-volume-rendering-dvr-raycasting/265104120, fetched 2026-10-26 (unofficial)
[S5] Direct volume rendering ray casting, https://slidetodoc.com/direct-volume-rendering-dvr-raycasting-jian-huang-this/, fetched 2026-10-29 (unofficial)
[S6] Real-time colouring and filtering with graphics shaders, https://doi.org/10.1093/mnras/stx1676, fetched 2026-10-26
