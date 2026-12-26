# 24-Region View-Dependent Visibility Preprocessing

## Overview
A preprocessing technique that decomposes the domain of viewing directions into 24 regions on a directional cube to extract a lower number of potentially visible voxels compared to the standard 6-region decomposition, improving extraction rate and rendering speed [S1, unofficial]. It solves the problem of excessive voxel extraction in view-dependent culling by tightening the occlusion check conditions based on the specific quadrant of the viewing direction, thereby reducing the number of boundary voxels that must be rendered [S1, unofficial]. It is distinguished from its sibling [Visibility Culling](6226-visibility-culling.md) by its explicit geometric decomposition of the viewing sphere into 24 directional sectors and the corresponding adjustment of the visibility function's neighbor-checking scope [S1, unofficial].

## How it works
**Inputs:**
*   Volume dataset with dimensions $I \times J \times K$ [S1, unofficial].
*   Viewing direction vector $\vec{d} = (d_x, d_y, d_z)$ [S1, unofficial].

**Outputs:**
*   Precomputed visibility masks $v_{region}(i, j, k)$ for all 24 regions [S1, unofficial].
*   During rendering: The specific visibility mask corresponding to the current viewing direction [S1, unofficial].

**Data Structures:**
*   **Visibility Mask:** A 3D boolean array of size $I \times J \times K$. Field `v[i][j][k]` indicates if voxel $(i,j,k)$ is potentially visible from the direction associated with the current region [S1, unofficial].
*   **Boundary Indicator:** A 3D boolean array of size $I \times J \times K$. The field $b(i, j, k)$ is used in the visibility condition, though its exact semantic definition is not provided in the sources [S1, unofficial].

**Steps:**
1.  **Decompose Viewing Directions:** Divide the domain of viewing directions into 24 regions [S1, unofficial]. This is achieved by assuming the principal component of the viewing direction is the $z$-coordinate [S1, unofficial]. The 24 regions correspond to the combinations of signs for $x$ and $y$ components relative to the principal $z$ axis [S1, unofficial]. Specifically, for the principal $z$ case, there are 4 quadrants in the $xy$-plane ($++, +-, -+, --$) [S1, unofficial].
2.  **Define Visibility Function:** For each region, define a visibility function $v(i, j, k)$ [S1, unofficial]. The function determines if a voxel is potentially visible based on occlusion by voxels "in front" of it along the viewing direction [S1, unofficial].
    *   For the case where $x > 0$ and $y > 0$ (and assuming $z$ is principal), the visibility function is:
        $$
        v(i, j, k) = \begin{cases} 
        1 & \text{if } k = 0 \text{ or } \\
        \exists l, m \text{ s.t. } i - 1 \leq l \leq i, \, j - 1 \leq m \leq j, \, v(l, m, k - 1) = 1 \text{ and } b(l, m, k - 1) = 0 \\
        0 & \text{otherwise.}
        \end{cases}
        $$
    *   This condition checks only four voxels at $k-1$ to determine if the current voxel is hidden [S1, unofficial]. This is a stricter condition than the general 6-region case which checks nine voxels [S1, unofficial].
    *   Similar functions are defined for the other 23 regions, adjusting the indices $l$ and $m$ and the depth index $k$ to reflect the specific occlusion direction for that region [S1, unofficial].
3.  **Precompute Masks:** Compute visibility masks for all 24 regions [S1, unofficial]. The preprocessing has to be performed for all the 24 regions to cover arbitrary viewing angles [S1, unofficial].
4.  **Select Mask at Runtime:** During rendering, determine which of the 24 regions the current viewing direction $\vec{d}$ falls into [S1, unofficial]. Select the precomputed visibility mask corresponding to that region [S1, unofficial].
5.  **Render:** Only voxels with $v(i, j, k) = 1$ are considered for ray casting or projection [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_visibility_mask(volume_dims, boundary_indicator, principal_axis='z', sign_x=1, sign_y=1):
    # Initialize 3D mask with zeros
    mask = [[[0 for _ in range(volume_dims[2])] for _ in range(volume_dims[1])] for _ in range(volume_dims[0])]
    # Base case: k=0 is always visible
    for i in range(volume_dims[0]):
        for j in range(volume_dims[1]):
            mask[i][j][0] = 1
    # Compute for k > 0
    for k in range(1, volume_dims[2]):
        for i in range(volume_dims[0]):
            for j in range(volume_dims[1]):
                visible = False
                # Determine neighbor range based on quadrant signs
                l_start = i - 1 if sign_x == 1 else i
                l_end = i + 1
                m_start = j - 1 if sign_y == 1 else j
                m_end = j + 1
                # Check 4 voxels at k-1
                for l in range(l_start, l_end):
                    for m in range(m_start, m_end):
                        if 0 <= l < volume_dims[0] and 0 <= m < volume_dims[1]:
                            if mask[l][m][k-1] == 1 and boundary_indicator[l][m][k-1] == 0:
                                visible = True
                                break
                    if visible: break
                mask[i][j][k] = 1 if visible else 0
    return mask
```

**Parameters:**
*   Number of regions: 24 [S1, unofficial].
*   Comparison baseline: 6 regions [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Principal Component Assumption:** The method assumes the $z$-coordinate is the principal component for the base formulas [S1, unofficial]. The method can be extended to arbitrary viewing directions since the preprocessing can be executed for any principal direction [S1, unofficial].
*   **Preprocessing Cost:** The preprocessing time increases significantly compared to the 6-region method because 24 masks must be computed instead of 6 [S1, unofficial].
*   **Storage:** Storage requirements increase compared to the 6-region method [S1, unofficial].

## Subtopics

### [View-Dependent Preprocessing](10832-view-dependent-preprocessing.md)
A parallel volume rendering phase repeated for every visualization instance to calculate workload, create local and global hypergraphs, and partition them. It prepares data for rendering by quantizing precision, computing gradients, and selecting octree levels. It is distinguished from its sibling [24-Region View-Dependent Visibility Preprocessing](6608-24-region-view-dependent-visibility-preprocessing.md) by its explicit use of hypergraph partitioning tools (PaToIl) and a screen-cell grid imposition for load balancing, whereas the sibling focuses on directional decomposition for voxel extraction [G]. Choose it when dynamic workload distribution and screen-space load balancing are prioritized over directional occlusion tightening.

## Operating characteristics
*   **Extraction Rate:** Significantly lower than the 6-region method [S1, unofficial]. On a low-resolution dataset, 24-region decomposition extracts 1.8% of voxels, compared to 3.4% for 6 regions [S1, unofficial]. On a high-resolution volume, it extracts 0.9% compared to 1.8% for 6 regions [S1, unofficial].
*   **Preprocessing Time:** Higher than 6-region method [S1, unofficial]. For a $256 \times 256 \times 225$ volume, preprocessing takes approximately 55-56 seconds (including gradient estimation and shading) [S1, unofficial].
*   **Rendering Speed:** Faster rendering due to fewer voxels extracted [S1, unofficial]. For the same volume, intermediate image generation drops from 213 msec (Phong) to 18 msec for final image, achieving frame rates of 15.9 Hz (Lambert) and 4.33 Hz (Phong) [S1, unofficial].
*   **Strengths:** Reduces the number of potentially visible voxels by roughly half compared to the 6-region method, leading to faster rendering [S1, unofficial].
*   **Limitations:** Increased preprocessing time and memory usage compared to the 6-region method [S1, unofficial].

## Background
Described in the context of interactive volume rendering for medical data visualization [S1, unofficial]. The method is detailed in a dissertation published around 2001-2002 (DOI: 10.2312/diss.20018138) [S1, unofficial]. It builds upon earlier view-dependent culling techniques that used 6-region decompositions, aiming to further optimize the extraction of boundary voxels by tightening the occlusion checks based on the specific quadrant of the viewing direction [S1, unofficial].

## Sources
[S1] Interactive Volume-Rendering Techniques for Medical Data Visualization, https://doi.org/10.2312/diss.20018138, fetched 2026-10-26 (unofficial)
