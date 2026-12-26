# Multiresolution MIP based on approximation pyramid

Also called: Progressive refinement from approximation pyramid

## Overview
This method performs progressive refinement of Maximum Intensity Projection (MIP) volume rendering by operating directly on the approximation levels of an approximation pyramid, thereby avoiding 3-D volume reconstruction at each refinement step [S1, S2]. Unlike sibling methods that use detail or adjunction pyramids, this approach is specifically chosen when the underlying data structure (e.g., value-sorted arrays) makes 3-D dilation inefficient, as it leverages the commutativity of MIP and the 2-D expansion operator inherent to approximation pyramids [S1, S2].

## How it works
**Inputs and Outputs**
- **Input:** An approximation pyramid sequence $f_0, f_1, \dots, f_{L-1}, f_L$ derived from the input data set $f$, where $f_j$ is the approximation at level $j$ and $L$ is the coarsest level index [S1, S2].
- **Output:** A sequence of progressively refined 2-D approximation images $\hat{\mathbf{M}}_\Theta^{(j)}(f)$ for $j = L, \dots, 0$ [S1, S2].

**Data Structures**
The approximation pyramid stores full 3-D volume data at each level $j$ [S1]. The memory storage required is of the same order of magnitude as storing the detail and coarsest approximation data in other pyramid schemes [S1].

**Parameters**
- $\Theta$: The viewing coordinate system orientation vector [S1, S2].
- $L$: The index of the coarsest level in the pyramid [S1, S2].
- Synthesis operator: Must be a dilation for the algorithm to be valid in the morphological context [S1].

**Algorithm Steps**
1. Choose the viewing orientation $\Theta$ [S1, S2].
2. Initialize the loop variable $j$ to $L$ and iterate down to $0$ [S1, S2].
3. For each level $j$, apply the MIP operator $\mathcal{M}_\Theta$ to the 3-D approximation volume $f_j$ to produce a 2-D image [S2].
4. Apply the 2-D expand operator $\psi_A^{jL}$ to the result, which consists of a $j$-fold composition of the basic 2-D expansion (upsampling followed by dilation with structuring element $\tilde{A}$, the MIP of the pyramid's structuring element $A$), expanding the image from level $j$ resolution to the base level $0$ resolution [S1, S2].
5. The result is the progressively refined MIP image:
   $$ \hat{\mathbf{M}}_\Theta^{(j)}(f) = \psi_A^{jL}(\mathcal{M}_\Theta(f_j)) $$
   [S2]

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multiresolution_mip_approximation_pyramid(f_pyramid, L, theta, A_tilde):
    """
    Perform progressive refinement of MIP using an approximation pyramid.
    Args:
        f_pyramid: List of 3D volumes [f_0, f_1, ..., f_L]. f_pyramid[j] is level j.
        L: Coarsest level index.
        theta: Viewing orientation vector.
        A_tilde: Structuring element for 2-D expansion (MIP of pyramid structuring element A).
    Returns:
        List of 2D images [img_L, img_{L-1}, ..., img_0].
    """
    refined_images = []
    for j in range(L, -1, -1):
        # 1. Apply MIP operator M_Theta to 3D volume f_j
        mip_image = project_mip(f_pyramid[j], theta)
        # 2. Apply 2-D expand operator j times: psi_A^{jL}
        expanded_image = mip_image
        for k in range(j):
            expanded_image = expand_one_level(expanded_image, A_tilde)
        refined_images.append(expanded_image)
    return refined_images

def project_mip(volume_3d, theta):
    # Standard MIP: for each 2D pixel, cast a ray along theta through volume_3d
    # and return the maximum voxel value encountered along the ray.
    # Implementation depends on ray-casting method [G].
    pass

def expand_one_level(image_2d, A_tilde):
    # 1. Upsample by factor 2 (nearest-neighbor replication)
    upscaled = upsample_2x(image_2d)
    # 2. Dilate with structuring element A_tilde
    dilated = max_filter(upscaled, A_tilde)
    return dilated

def upsample_2x(image_2d):
    # Insert a copy of each row and column to double resolution
    return [[val for val in row for _ in range(2)] for row in image_2d for _ in range(2)]

def max_filter(image, se):
    # Morphological dilation: for each pixel, take the maximum value
    # within the footprint defined by structuring element se
    pass # [G] Standard morphological operation
```

**Edge Cases and Pitfalls**
- **Memory Usage:** Storing the full approximation pyramid $f_0 \dots f_L$ requires memory storage of the same order of magnitude as storing detail and coarsest approximation data in other pyramid schemes [S1].
- **Synthesis Operator:** The synthesis operator for the pyramid must be a dilation for the algorithm to be valid in the morphological context [S1].
- **Data Format:** This method is particularly suitable for value-sorted arrays where 3-D dilation is inefficient, as it avoids 3-D reconstruction [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Avoids 3-D reconstruction during refinement, allowing direct image-plane refinement, and is efficient for data structures where 3-D dilation is costly [S1, S2].
- **Limitations:** High memory consumption due to storing full approximation volumes at all levels [S1].
- **When to use:** When the input data is stored in a format (e.g., value-sorted arrays) that makes 3-D dilation inefficient, or when fast progressive refinement without 3-D reconstruction is desired [S1, S2].
- **When not to use:** When memory is limited, as the approximation pyramid consumes more memory than detail or adjunction pyramids [S1].

## Background
The method is part of the family of multiresolution MIP algorithms based on morphological pyramids, introduced in the context of comparing different pyramid structures for volume rendering [S1, S2]. It was developed to address the inefficiency of 3-D dilation in detail pyramids when applied to certain data structures like value-sorted arrays [S1, S2]. The approach leverages the properties of approximation pyramids where the MIP operator commutes with the 2-D expansion operator, allowing for direct refinement in the image plane [S1, S2].

## Sources
[S1] Comparison of Morphological Pyramids for Multiresolution MIP Volume Rendering, https://doi.org/10.2312/vissym/vissym02/061-070, fetched 2026-10-29
[S2] PDF Comparison of Morphological Pyramids for Multiresolution MIP Volume ..., https://www.cs.rug.nl/~roe/publications/MultiresMIPMorphPyrCompare-Vissym02.pdf, fetched 2026-11-16
