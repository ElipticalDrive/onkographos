# Feature Finding via Transfer Function Specification

Also called: Feature Finding via TF Specification

## Overview
Feature Finding via Transfer Function Specification is a method for deriving classification parameters from visual feedback or prior data knowledge to reduce manual effort in exploratory volume rendering [S1, S2]. It distinguishes itself from sibling methods by linking 2D screen-space selections or 1D scalar distributions directly to transfer function components, rather than relying solely on local geometric properties or multi-dimensional flow fields [S1, S2, 5450-texture-based-transfer-function.md, 5451-distance-based-transfer-function.md, 5845-size-based-transfer-functions.md, 15166-multi-dimensional-transfer-functions-for-3d-flow-visualizati.md].

## How it works
The method operates in two primary modes: histogram-based feature discovery for scalar homogeneity and viewport-based component generation for interactive editing [S1, S2].

### Inputs and Outputs
*   **Inputs:** Scalar volume dataset $V$ [S1, S2]. For viewport mode, a 2D rectangular selection region $R$ in screen space [S2]. For histogram mode, the goal of finding homogenous regions [S1].
*   **Outputs:** A transfer function component $F(i)$ or a modified transfer function mapping intensity $i$ to opacity/color [S2].

### Data Structures
*   **Relative Visibility Histogram ($H_G$):** A 1D array where index $i$ corresponds to a scalar value bin, and the value represents the relative visibility (frequency of visible pixels) for that scalar range within the selected view frustum [S2].
*   **Transfer Function Component ($F$):** A function mapping scalar intensity $i$ to a weight or opacity value [S2].

### Steps

#### Mode 1: Histogram-Based Feature Finding
1.  Compute a 1D histogram of the scalar values in the volume $V$ [S1].
2.  Identify scalar ranges corresponding to homogenous regions or known tissue densities (e.g., in CT scans) [S1].
3.  Define the transfer function to highlight these specific scalar ranges [S1].

#### Mode 2: Feature Specification Using Transfer Function Components
1.  **Selection:** The user selects a rectangular region $R$ in the 2D rendered image, typically centered on a point of interest (e.g., mouse cursor) [S2].
2.  **Frustum Projection:** Determine the 3D view frustum corresponding to the 2D region $R$ [S2].
3.  **Histogram Computation:** Compute the relative visibility histogram $H_G$ for all sample points within the view frustum defined by $R$ [S2].
4.  **Component Generation:** For each intensity bin $i$, calculate the transfer function component value $F(i)$ using the following rule [S2]:

    $$
    F(i) = \begin{cases} 
    H_G(i) & \text{if } H_G(i) > 0 \\
    0 & \text{otherwise}
    \end{cases}
    $$

    Where $H_G(i)$ is the value of the relative visibility histogram at intensity $i$ [S2].
5.  **Composition:** The resulting components $F(i)$ can be composed into a new transfer function for the full dataset, allowing separate modification of colors and opacities for individual features [S2].

### Parameters
*   **Region Size:** The dimensions of the rectangular selection $R$ in 2D screen space. It is modifiable according to user need. Typical default: Centered around a single point (e.g., mouse cursor) [S2].

### Edge Cases and Pitfalls

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_tf_component_from_viewport(volume, camera, selection_rect):
    # 1. Determine visible samples within the 2D selection region
    visible_scalars = []
    for sample in volume.all_samples():
        # [G] Project sample to 2D screen coordinates using camera parameters
        sx, sy = camera.project_to_screen(sample.position)
        # Check if projection falls within the rectangular selection
        if selection_rect.x_min <= sx <= selection_rect.x_max and \
           selection_rect.y_min <= sy <= selection_rect.y_max:
            # [G] Check visibility against depth buffer or ray casting
            if sample.depth <= camera.get_depth_at(sx, sy):
                visible_scalars.append(sample.value)
                
    # 2. Compute relative visibility histogram H_G
    scalar_min, scalar_max = volume.scalar_range
    num_bins = int(scalar_max - scalar_min) + 1
    H_G = [0] * num_bins
    for val in visible_scalars:
        bin_idx = int(val - scalar_min)
        if 0 <= bin_idx < num_bins:
            H_G[bin_idx] += 1
            
    # 3. Generate Transfer Function Component F(i)
    F = {}
    for i in range(num_bins):
        F[i] = H_G[i] if H_G[i] > 0 else 0
    return F

def find_homogenous_regions(volume):
    # 1. Compute 1D histogram of scalar values
    scalar_min, scalar_max = volume.scalar_range
    num_bins = int(scalar_max - scalar_min) + 1
    hist = [0] * num_bins
    for sample in volume.all_samples():
        bin_idx = int(sample.value - scalar_min)
        if 0 <= bin_idx < num_bins:
            hist[bin_idx] += 1

    # 2. Identify peaks or flat regions in the histogram
    # [G] Specific algorithm for identifying "homogenous regions" (e.g., thresholding, peak detection) is not detailed in sources.
    scalar_ranges = []
    return scalar_ranges
```

## Subtopics

### Feature Specification Using Transfer Function Components
A variant where features are automatically generated as transfer function components based on relative visibility histograms derived from user-selected 2D viewport regions [S2]. It sets itself apart by allowing high-level feature editing (emphasizing, adding, or removing) through direct screen-space interaction [S2]. Choose this when interactive, view-dependent feature isolation is required [S2]. Link: [Feature-Based Transfer Functions](13183-feature-based-transfer-functions.md).

## Operating characteristics
*   **Strengths:** Reduces manual effort in exploratory visualization; leverages prior knowledge (e.g., CT densities) [S1]; allows intuitive, view-dependent feature selection [S2].
*   **Limitations:** Still requires some user intervention for region selection or histogram interpretation [S1]; visibility-based components may be sensitive to camera position and occlusion [S2].
*   **When to use:** Exploratory volume rendering where users need to quickly isolate features based on visual appearance or known scalar properties [S1, S2].
*   **When not to use:** Not given in the sources [S2].

## Background
The method addresses the manual nature of transfer function specification in exploratory tasks [S1, S2]. It builds on the principle that prior knowledge (e.g., tissue densities in CT) can guide feature finding [S1]. The viewport-based component approach was proposed to provide a more robust representation of user interest than simple point clicks, using relative visibility histograms to capture visually dominant features [S2].

## Sources
[S1] Direct Volume Rendering: A 3D Plotting Technique for ..., https://www.sci.utah.edu/~cscheid/pubs/dvr.pdf, fetched 2026-10-27
[S2] Intuitive Transfer Function Editing Using Relative Visibility Histograms, https://doi.org/10.24132/jwscg.2018.26.1.6, fetched 2026-10-26
