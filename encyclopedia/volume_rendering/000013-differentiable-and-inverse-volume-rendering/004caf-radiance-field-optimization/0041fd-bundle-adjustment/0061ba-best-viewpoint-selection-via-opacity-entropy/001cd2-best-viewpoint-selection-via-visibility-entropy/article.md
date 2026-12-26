# Best Viewpoint Selection via Visibility Entropy

Also called: Surface-based viewpoint entropy, Viewpoint Entropy, Viewpoint Entropy for Surfaces, Viewpoint Evolution Entropy, Visibility Channel, Visibility Entropy, Vázquez et al. viewpoint entropy

## Overview
Best Viewpoint Selection via Visibility Entropy is a metric that evaluates viewpoint optimality by measuring the uniformity of the visibility distribution of a 3D dataset's elements [S1, unofficial][S3, book]. It selects representative views that maximize information content by ensuring visible features are distributed as evenly as possible across the projection plane [S1, unofficial][S3, book]. Unlike [Best Viewpoint Selection via Opacity Entropy](1121-best-viewpoint-selection-via-opacity-entropy.md), which optimizes opacity entropy, Visibility Entropy (VE) models the relationship between viewpoints and data elements using a probabilistic visibility channel [S1, unofficial].

## How it works
The method defines a probabilistic channel between a set of viewpoints and the elements of the 3D data, calculates the conditional probability of each element being visible from a given viewpoint, and computes the entropy of this distribution [S1, unofficial][S3, book].

### Inputs and Outputs
*   **Input**: A 3D dataset (volume grid or surface mesh) and a set of candidate viewpoints $V$ [S1, unofficial][S3, book].
*   **Output**: The viewpoint $v \in V$ that maximizes the Viewpoint Entropy $H(Z|v)$ [S1, unofficial][S3, book].

### Data Structures
1.  **Visibility Values**: For each viewpoint $v$ and data element $z$, a visibility value $vis(z|v)$ is computed [S1, unofficial].
    *   For volumes: $vis(z|v)$ is the contribution of voxel $z$ to the final rendered image [S1, unofficial].
    *   For surfaces: $vis(z|v)$ is derived from the projected area $A_j$ of face $j$ in the 2D projection [S3, book].
2.  **Probability Distributions**:
    *   $p(z|v)$: Conditional probability of element $z$ given viewpoint $v$ [S1, unofficial].
    *   $p(v)$: Importance or selection probability of viewpoint $v$ [S1, unofficial].
    *   $p(z)$: Average visibility of element $z$ across all viewpoints [S1, unofficial].

### Steps and Formulas

**1. Compute Visibility Contributions**
For each viewpoint $v$ and each element $z$:
*   **Volumes**: Determine $vis(z|v)$, the contribution of voxel $z$ to the image [S1, unofficial].
*   **Surfaces**: Render the mesh with a unique color per face. Count the number of pixels belonging to each face $j$ to determine the projected area $A_j$ [S3, book]. Let $A_0$ be the background area [S3, book].

**2. Compute Captured Visibility**
Calculate the total captured visibility for viewpoint $v$ over all elements $Z$:
$$ vis(v) = \sum_{z \in Z} vis(z|v) $$
For surfaces, this corresponds to the total screen area $S = \sum_{j=0}^{m} A_j$, where $m$ is the number of mesh faces [S1, unofficial][S3, book].

**3. Compute Conditional Probabilities**
Calculate the transition probability $p(z|v)$ for each element $z$ given viewpoint $v$:
$$ p(z|v) = \frac{vis(z|v)}{vis(v)} $$
This ensures the normalization constraint $\sum_{z \in Z} p(z|v) = 1$ is fulfilled [S1, unofficial].

**4. Compute Viewpoint Entropy (VE)**
The Viewpoint Entropy for viewpoint $v$ is defined as the entropy of the conditional distribution $p(Z|v)$:
$$ H(Z|v) = - \sum_{z \in Z} p(z|v) \log p(z|v) $$
Base 2 is explicitly used in the surface formulation [S3, book], while the general definition uses an unspecified logarithm base [S1, unofficial].

**5. Select Best Viewpoint**
Select the viewpoint $v^*$ that maximizes the entropy:
$$ v^* = \arg \max_{v \in V} H(Z|v) $$
The maximum VE is obtained when a viewpoint sees all elements with equal projected visibility (uniform distribution) [S1, unofficial]. The minimum VE occurs when visibility is captured from only a few elements [S1, unofficial].

### Surface-Specific Implementation (Vázquez et al.)
For surface meshes, the normalized Viewpoint Entropy $E$ is calculated as [S3, book]:
$$ E = - \frac{1}{\log_2(m + 1)} \sum_{j=0}^{m} \frac{A_j}{S} \log_2 \frac{A_j}{S} $$
Where:
*   $m$ is the number of mesh faces [S3, book].
*   $A_j$ is the projected area of the $j$-th face ($j=1 \dots m$) [S3, book].
*   $A_0$ is the background area [S3, book].
*   $S = \sum_{j=0}^{m} A_j$ is the total screen area [S3, book].
*   The range of $E$ is $[0.0, 1.0]$ [S3, book]. $E=0.0$ occurs when all faces are invisible [S3, book]. $E=1.0$ occurs when all faces share the same area [S3, book].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_visibility_entropy(dataset_type, dataset, viewpoints):
    best_viewpoint = None
    max_entropy = -1.0

    for v in viewpoints:
        if dataset_type == "surface":
            areas = []
            # Assign a different color to each face to discriminate them [S3, book]
            for face in dataset.faces:
                # Count the number of pixels belonging to the face in the 2D projection [S3, book]
                # Not given in the sources. Standard rasterization counts pixels of the assigned color.
                pixel_count = 0
                areas.append(pixel_count)
            # A_0 is the background area [S3, book]
            S = sum(areas)
            if S == 0:
                entropy = 0.0
            else:
                sum_term = 0.0
                for A_j in areas:
                    if A_j > 0:
                        prob = A_j / S
                        sum_term -= prob * math.log2(prob)
                entropy = sum_term / math.log2(len(areas))
        else:
            vis_values = []
            total_vis = 0.0
            for z in dataset.voxels:
                # vis(z|v) is the contribution of this voxel to the final image [S1, unofficial]
                # Not given in the sources. Typically computed via volume raycasting.
                vis_z_v = 0.0
                vis_values.append(vis_z_v)
                total_vis += vis_z_v
            if total_vis == 0:
                entropy = 0.0
            else:
                entropy = 0.0
                for vis_z_v in vis_values:
                    p_z_v = vis_z_v / total_vis
                    if p_z_v > 0:
                        entropy -= p_z_v * math.log2(p_z_v)

        if entropy > max_entropy:
            max_entropy = entropy
            best_viewpoint = v

    return best_viewpoint, max_entropy
```

### Parameters
*   **$vis(z|v)$**: Visibility of voxel/face $z$ from viewpoint $v$. For volumes, this is the contribution to the final image [S1, unofficial]. For surfaces, this is the projected pixel count or area [S3, book].
*   **$p(v)$**: Input probability distribution (importance of viewpoint $v$). In the context of mutual information (VMI), $p(v)$ is obtained by normalizing captured visibility: $p(v) = vis(v) / \sum_{v \in V} vis(v)$ [S1, unofficial]. In [Viola 2006], uniform importance was assigned to each viewpoint [S1, unofficial].
*   **$p(z)$**: Output probability distribution (average visibility of voxel $z$): $p(z) = \sum_{v \in V} p(v)p(z|v)$ [S1, unofficial].

### Edge Cases and Pitfalls
*   **Zero Visibility**: If $vis(v) = 0$ (no elements visible), entropy is defined as $0.0$ to maintain the metric's range [S3, book].
*   **Degenerate Faces**: In surface rendering, faces with zero area contribute $0$ to the sum [G].
*   **Background Inclusion**: The surface formulation explicitly includes the background area $A_0$ in the entropy calculation to ensure a balanced distribution metric [S3, book].
*   **Evaluation Grid**: The actual calculation for surfaces is evaluated at vertices of a reference mesh covering the viewing sphere [S3, book].

## Subtopics

### Importance-Driven Strategy
A strategy presented by Viola et al. that emphasizes objects of interest within the contextual volume by combining intelligent viewpoint selection with alternative visual representations of the volume [S4]. It exploits viewpoint selection to guide the rendering style, rather than selecting a static camera angle alone [S4].

## Operating characteristics
*   **Time Complexity**: Not given in the sources [S1, unofficial][S2][S3, book][S4].
*   **Memory Complexity**: Not given in the sources [S1, unofficial][S2][S3, book][S4].
*   **Strengths**: The metric is robust to discretization and resolution changes in the volume data set, and the same behavior applies to polygonal data [S1, unofficial]. It provides a mathematically grounded measure of visibility balance [S3, book].
*   **Limitations**: The method requires computing visibility for all elements from all candidate viewpoints, which can be computationally intensive for large datasets [S1, unofficial].

## Background
The concept of the visibility channel and Viewpoint Entropy was introduced in volume visualization to address the challenge of selecting the most representative views of a dataset [S1, unofficial]. The foundational work on Viewpoint Mutual Information (VMI) and VE was presented by Viola et al. in 2006 [S1, unofficial][S4]. The specific normalized formulation for surface meshes based on projected face areas was detailed by Vázquez et al. [S3, book]. The method has been applied in 3D visualization and direct volume rendering to automate optimal viewpoint selection [S2].

## Sources
[S1] Advanced illumination and view-selection techniques for volume rendering and its application to medical imaging, http://hdl.handle.net/10803/371154, fetched 2026-10-27 (unofficial)
[S2] Optimal View Point Selection in Direct Volume Rendering for 3D Visualization, https://doi.org/10.22266/ijies2017.0630.35, fetched 2026-10-26
[S3] Previewing Volume Decomposition Through Optimal Viewpoints, https://doi.org/10.4230/dfu.vol2.sciviz.2011.346, fetched 2026-10-26 (book)
[S4] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
