# NUI-VR2 Workflow


## Overview
NUI-VR2 is an end-to-end volume interaction, image segmentation, and volume rendering system designed for virtual reality (VR) environments [S1]. It addresses the dimensional limitations of traditional 2D input devices by integrating natural user interaction with interactive image segmentation to highlight target regions [S1]. Unlike methods relying on high-dimensional transfer function editing, NUI-VR2 transforms the original volume into a probability map via segmentation, which is then rendered using a simple linear transfer function [S1]. It builds on [Interactive Semi-supervised Segmentation with Cross-Dimension Guidance](22095-interactive-semi-supervised-segmentation-with-cross-dimensio.md) but operates within an immersive VR space using voice and gesture inputs [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** An $m \times n \times k$ volumetric dataset; user-provided seeds (points within the target) and boundary masks (regions outside the target) generated via NUI [S1].
*   **Output:** A rendered volume highlighting the target region [S1].

**Data Structures:**
1.  **Seed Feature Matrix:** Dimensions $s \times r$, where $s$ is the number of seeds and $r$ is the number of selected features [S1].
2.  **Feature Volume:** Dimensions $m \times n \times k \times r$, containing the computed features for every voxel in the volume [S1].
3.  **Probability Volume:** Dimensions $m \times n \times k$, containing segmentation probabilities for each voxel [S1].

**Parameters:**
*   $m, n, k$: Dimensions of the volume [S1].
*   $s$: Number of seeds recorded by the user [S1].
*   $f$: Number of predefined features computed for each seed [S1].
*   $r$: Number of features selected from the $f$ features ($r \le f$) [S1].

**Steps:**
1.  **Browsing and Interaction:** Users browse the volume in VR using voice commands and gestures to locate the target [S1].
2.  **Seed and Mask Generation:** Users record $s$ seeds within the target and generate 3D boundary masks outside the target using the NUI system [S1].
3.  **Seed Feature Computation:** Compute $f$ predefined features for each of the $s$ seeds. This results in an $s \times f$ seed feature matrix [S1].
4.  **Feature Selection:** Select $r$ features from the $f$ available features. This reduces the seed feature matrix to $s \times r$ [S1].
5.  **Volume Feature Computation:** Compute the $r$ selected features for the entire volume. This results in an $m \times n \times k \times r$ feature volume [S1].
6.  **Segmentation:** Apply an image segmentation algorithm using the seed matrix ($s \times r$), the feature volume ($m \times n \times k \times r$), and optionally the boundary masks. The output is an $m \times n \times k$ probability volume where the target region carries larger values than others [S1].
7.  **Rendering:** Render the probability volume using a simple linear transfer function to highlight the target [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def nui_vr2_workflow(volume, seeds, boundary_masks, f, r):
    """
    Executes the NUI-VR2 workflow for volume segmentation and rendering.
    Args:
        volume: 3D array of shape (m, n, k) representing the input data.
        seeds: List of s 3D coordinates representing user-recorded seeds.
        boundary_masks: Optional 3D boolean array for regions outside the target.
        f: Number of predefined features computed for each seed.
        r: Number of features selected from f features.
    Returns:
        rendered_output: The final rendered visualization.
    """
    m, n, k = volume.shape
    s = len(seeds)

    # Step 3: Seed Feature Computation
    # Compute f predefined features for each seed [S1]
    seed_feature_matrix = [[0.0] * f for _ in range(s)]
    for i in range(s):
        for j in range(f):
            # Sources do not specify the exact feature extraction algorithm [G]
            seed_feature_matrix[i][j] = 0.0

    # Step 4: Feature Selection
    # Select r features from f features [S1]
    # Sources do not specify the feature selection algorithm [G]
    selected_indices = list(range(r))
    reduced_seed_matrix = [[seed_feature_matrix[i][j] for j in selected_indices] for i in range(s)]

    # Step 5: Volume Feature Computation
    # Compute the r selected features for the entire volume [S1]
    feature_volume = [[[[0.0] * r for _ in range(k)] for _ in range(n)] for _ in range(m)]
    for x in range(m):
        for y in range(n):
            for z in range(k):
                for idx, feat_idx in enumerate(selected_indices):
                    # Sources do not specify the exact feature extraction algorithm [G]
                    feature_volume[x][y][z][idx] = 0.0

    # Step 6: Segmentation
    # Apply image segmentation using seed matrix, feature volume, and optional masks [S1]
    # Sources do not specify the exact segmentation technique [G]
    probability_volume = [[[0.0] * k for _ in range(n)] for _ in range(m)]

    # Step 7: Rendering
    # Render probability volume with a simple linear transfer function [S1]
    # Linear transfer function maps probability values to opacity/color [G]
    rendered_output = probability_volume

    return rendered_output
```

**Edge Cases and Pitfalls:**
*   **Precision:** The method relies on accurate feature computation and segmentation. The target region will carry larger values than others in the probability volume [S1].
*   **Boundary Masks:** The use of boundary masks is optional [S1].
*   **Feature Selection:** The choice of $r$ features reduces the seed feature matrix from $s \times f$ to $s \times r$ [S1].

## Operating characteristics
*   **Time Complexity:** The workflow involves computing features for $s$ seeds and $m \times n \times k$ voxels [S1]. Not given in the sources.
*   **Memory Complexity:** Requires storing the seed feature matrix ($s \times r$), the feature volume ($m \times n \times k \times r$), and the probability volume ($m \times n \times k$) [S1].
*   **Strengths:** Eliminates dimensional limitations of 2D devices by using VR and NUI; improves user experience through immersive interaction; simplifies the final rendering step by using a linear transfer function on a probability map [S1].
*   **Limitations:** Relies on the quality of predefined features and the segmentation algorithm; requires VR hardware (e.g., Oculus Rift, Kinect) which may limit accessibility [S1].
*   **When to Use:** Suitable for medical image segmentation and visualization where interactive, intuitive exploration in 3D is beneficial [S1].

## Background
NUI-VR2 was introduced in a 2022 paper published in *Virtual Reality* [S1]. It was designed to address the challenges of visualizing 3D volumes using traditional 2D input devices, which suffer from dimensional limitations [S1]. The system integrates natural user interaction (using Kinect for voice and gesture tracking) with image segmentation techniques [S1]. It uses a portable VR headset (Oculus Rift) to make the system more accessible compared to theatre-like environments [S1]. The workflow transforms the original volume into a probability map via segmentation, which is then rendered with a simple linear transfer function to highlight the target [S1].

## Sources
[S1] A VR-based volumetric medical image segmentation and visualization system with natural human interaction, https://doi.org/10.1007/s10055-021-00577-4, fetched 2026-10-26
