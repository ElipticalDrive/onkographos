# Multivariate Transfer Function Design based on User-Selected Samples

Also called: Interactive TF design with KDE, KDE-based Multivariate TF from Spatial Samples, Probing-based TF workflow, Sample-based HDTF generation, User-Selected Sample Based TF Design, User-Selected Sample TF Design

## Overview
This method automates the creation of high-dimensional transfer functions (HDTFs) and 2D Gaussian transfer functions by extracting data value distributions from user-selected spatial regions in a volume dataset [S1, unofficial]. It solves the problem of cumbersome manual exploration in high-dimensional transfer function spaces by allowing users to probe features directly in the spatial domain via slices and automatically generating robust TFs using Kernel Density Estimation (KDE) [S1, unofficial]. Unlike direct manipulation widgets which rely on continuous parameter adjustment in abstract spaces, this approach replaces initial parameter tuning with discrete selection-and-refinement driven by spatial sampling and density estimation [S1, unofficial].

## How it works
The method operates in three stages: Data Probing, Qualitative Analysis, and Optional Refinement [S1, unofficial]. It requires a multivariate volume dataset and produces a labeled volume or refined feature set [S1, unofficial].

**Data Structures and Layout**
The system utilizes four tightly linked views [S1, unofficial]:
1. **Multipanel View:** Displays slices of the multivariate data, showing associated data attributes simultaneously [S1, unofficial].
2. **Volume Rendering View:** Displays the final rendered volume using directional occlusion shading [S1, unofficial].
3. **Projection View:** Displays 2D Gaussian TFs in a dimensionality-reduced space [S1, unofficial].
4. **High-Dimensional Transfer Function (HDTF) View:** Displays HDTFs using Parallel Coordinate Plots (PCPs) and pairwise scatter plots [S1, unofficial].

**Inputs**
* Multivariate volume dataset $V$ with $D$ attributes [S1, unofficial].
* User selection in the spatial domain (lasso or magic wand stroke) [S1, unofficial].

**Outputs**
* High-Dimensional Transfer Function (HDTF) represented in PCP [S1, unofficial].
* 2D Gaussian Transfer Function [S1, unofficial].
* Rendered volume with extracted features [S1, unofficial].

**Algorithm Steps**

1. **Data Probing:** The user examines multivariate data slices in the multipanel view [S1, unofficial]. Regions of interest (ROIs) are selected using either:
    * **Lasso Tool:** Drawing a closed curve around features [S1, unofficial].
    * **Magic Wand Tool:** Applying a stroke to select regions of interest for data value querying [S1, unofficial].

2. **Voxel Query:** A voxel query operation retrieves the multivariate data values $\{ \mathbf{x}_i \}_{i=1}^N$ for all voxels within the selected ROI, where $\mathbf{x}_i \in \mathbb{R}^D$ is the attribute vector for voxel $i$, and $N$ is the number of selected voxels [S1, unofficial].

3. **HDTF Generation via KDE:** Kernel Density Estimation (KDE) is applied to the queried samples $\{ \mathbf{x}_i \}$ to automatically generate the HDTF and robustly discard outliers [S1, unofficial]. The probability density function $p(\mathbf{x})$ is estimated as:
    $$ p(\mathbf{x}) = \frac{1}{N h^D} \sum_{i=1}^{N} K\left(\frac{\mathbf{x} - \mathbf{x}_i}{h}\right) $$
    where $K$ is the kernel function (typically Gaussian) and $h$ is the bandwidth parameter [G]. The resulting density distribution defines the transfer function in the high-dimensional space, visualized in the PCP [S1, unofficial].

4. **2D Gaussian TF Generation (Alternative):** Alternatively, a Gaussian Mixture Model (GMM) is used to generate 2D Gaussian TFs in a dimensionality-reduced space [S1, unofficial]. This provides a simpler alternative for extracting distinct features [S1, unofficial].

5. **Rendering:** The extracted features are rendered in the volume rendering view [S1, unofficial]. Directional occlusion shading is used instead of standard Phong shading to overcome artifacts inherent in multivariate cases [S1, unofficial].

6. **Optional Refinement:** If features share similar data value ranges, the user can apply direct volume selection tools (segmentation brushes or lassos) on either the volume rendering view or the multipanel view to refine the classification [S1, unofficial].

7. **Iteration:** Steps 1–6 are iterated until the user is satisfied, after which the labeled volume is output [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def design_tf_from_samples(volume_data, user_selection_tool):
    # Stage A: Data Probing
    selected_voxel_indices = user_selection_tool(volume_data)
    if not selected_voxel_indices:
        return None

    # Stage B: Qualitative Analysis
    samples = [volume_data[idx] for idx in selected_voxel_indices]
    if not samples:
        return None

    # HDTF Generation via KDE
    hdtf = compute_kde(samples)

    # Display HDTF in Parallel Coordinate Plot (PCP)
    # Visualization step: renders PCP from hdtf grid and densities
    display_pcp(hdtf)

    # Alternative: 2D Gaussian TF Generation
    tf_2d = compute_gmm_2d(samples)
    # Visualization step: renders 2D Gaussian widgets from tf_2d parameters
    display_2d_gaussian(tf_2d)

    # Rendering with directional occlusion shading
    rendered_volume = render_volume(volume_data, hdtf, shading='directional_occlusion')

    # Stage C: Optional Refinement
    refined_selection = apply_volume_selection_tools(volume_data, rendered_volume)
    if refined_selection:
        return design_tf_from_samples(volume_data, lambda: refined_selection)

    return hdtf, tf_2d

def compute_kde(samples, bandwidth=1.0):
    # Evaluates KDE formula: p(x) = (1/(N h^D)) * sum(K((x - xi)/h)) [G]
    N = len(samples)
    D = len(samples[0])
    grid_size = 10
    grid = generate_normalized_grid(D, grid_size)
    densities = []
    for x in grid:
        density = 0.0
        for xi in samples:
            diff = [(x[j] - xi[j]) / bandwidth for j in range(D)]
            kernel_val = math.exp(-0.5 * sum(d**2 for d in diff))
            density += kernel_val
        density /= (N * (bandwidth ** D))
        densities.append(density)
    return {"grid": grid, "densities": densities}

def generate_normalized_grid(D, size):
    # Generates a D-dimensional grid with coordinates in [0, 1]
    grid = []
    indices = [range(size) for _ in range(D)]
    for combo in itertools.product(*indices):
        point = [i / (size - 1) for i in combo]
        grid.append(point)
    return grid

def compute_gmm_2d(samples):
    # Projects samples to 2D principal components and fits Gaussian mixture [G]
    # Sources do not specify the exact GMM fitting algorithm.
    return {"means": [], "covariances": [], "weights": []}

def display_pcp(hdtf):
    pass

def display_2d_gaussian(tf_2d):
    pass

def render_volume(volume_data, hdtf, shading):
    # Applies transfer function and directional occlusion shading
    return volume_data

def apply_volume_selection_tools(volume_data, rendered_volume):
    # Returns refined voxel indices or None
    return None
```

**Parameters**
* **KDE Bandwidth ($h$):** Not given in the sources [S1, unofficial].
* **Kernel Function:** Gaussian (implied by "Gaussian TF" and standard KDE practice) [S1, unofficial].
* **Shading Model:** Directional occlusion shading (specifically to overcome Phong shading artifacts in multivariate cases) [S1, unofficial].

**Edge Cases and Pitfalls**
* **Phong Shading Artifacts:** Standard Phong shading produces artifacts in multivariate cases; directional occlusion shading must be used [S1, unofficial].
* **Similar Data Ranges:** Features sharing similar data value ranges may be difficult to separate; direct volume selection tools are required for refinement [S1, unofficial].
* **Outliers:** KDE is used specifically to robustly discard outliers from queried samples, but the sensitivity to bandwidth selection is not detailed [S1, unofficial].

## Subtopics

### [Design Gallery Interface](9489-design-gallery-interface.md)
The Design Gallery Interface is a visualization exploration method that presents users with a gallery of distinct, pre-rendered thumbnails generated from arbitrary transfer function settings, allowing them to select and refine features of interest. It solves the problem of intractable manual exploration in high-dimensional or multivariate transfer function spaces by abstracting the parameter space into visual outcomes, requiring little user effort to understand multiple data aspects simultaneously. It is distinguished from direct manipulation widgets by replacing continuous parameter adjustment with a discrete selection-and-refinement workflow driven by automated sampling and genetic algorithms.

## Operating characteristics
* **Time Complexity:** Not given in the sources [S1, unofficial].
* **Memory Complexity:** Not given in the sources [S1, unofficial].
* **Performance:** The method has been successfully applied to simulation and complicated seismic datasets [S1, unofficial].
* **Strengths:** Makes multivariate volumetric data visualization more accessible for domain users by automating HDTF generation and reducing the need for manual parameter tuning in abstract spaces [S1, unofficial]. KDE robustly discards outliers [S1, unofficial].
* **Limitations:** Manual TF editing on PCPs can still be cumbersome for geophysicists, motivating the need for this semi-automatic approach [S1, unofficial].
* **When to use:** When exploring complex multivariate volume datasets (e.g., seismic surveys) where manual exploration of high-dimensional TF spaces is difficult [S1, unofficial].
* **When not to use:** Not given in the sources.

## Background
The method addresses the limitations of state-of-the-art methods like QVAPOR, which require users to explore volumes using parameter views (PCPs or histograms) that can be cumbersome for domain experts [S1, unofficial]. It is part of a broader effort to create interactive multivariate volume visualization systems that bridge the gap between spatial domain interaction and abstract TF design [S1, unofficial].

## Sources
[S1] MULTIVARIATE TRANSFER FUNCTION DESIGN, https://www.sci.utah.edu/~lzhou/dissertation_final_zhoul.pdf, fetched 2026-10-27 (unofficial)
