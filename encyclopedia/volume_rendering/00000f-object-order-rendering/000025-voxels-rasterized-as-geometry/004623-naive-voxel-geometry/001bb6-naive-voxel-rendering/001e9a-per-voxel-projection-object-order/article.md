# Per-voxel Projection (Object-order)

Also called: Histogram-based sorting, Object Space Approach, Object order voxel projection with value-sorted array, Object-order voxel projection, Voxel projection with value sorting, Voxel space projection

## Overview
Per-voxel projection is an object-order volume rendering technique that iterates through volume data, projecting individual voxels onto the 2D image plane to accumulate pixel values [S1, S3][S4, unofficial]. It solves the problem of efficiently rendering properties like Maximum Intensity Projection (MIP) by avoiding expensive read-compare-write GPU cycles [S3], differing from its sibling [Front-to-Back Object-Order Projection](11222-front-to-back-object-order-projection.md) by using value-sorted or depth-sorted traversal instead of a Z-buffer [S3][S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume dataset $V$ of dimensions $W \times H \times D$.
*   **Output:** A 2D image plane $I$ of dimensions $W_{img} \times H_{img}$.
*   **Auxiliary Data:** A value-sorted array of non-zero voxel positions and a cumulative histogram array [S1, S3].

**Data Structures:**
1.  **Value-Sorted Array ($A_{pos}$):** An array containing the 3D coordinates $(x, y, z)$ of all "interesting" voxels. "Interesting" voxels are defined as those with a non-zero grey value [S1, S3]. Zero voxels are excluded because they do not contribute to MIP maxima [S1].
2.  **Cumulative Histogram Array ($A_{hist}$):** An array storing cumulative counts of voxels, used to map grey values to positions in $A_{pos}$ [S1, S3].
3.  **Image Plane ($I$):** A buffer initialized to the minimum representable value (e.g., $0$ for unsigned data) to support overwriting accumulation [G].

**Numbered Steps:**
1.  **Filtering and Sorting:**
    *   Iterate through the volume $V$.
    *   Identify all voxels with a non-zero grey value [S1].
    *   Sort these voxels based on their grey values [S1, S3]. For MIP, the sources indicate projecting from low to high value so that higher values overwrite lower ones in the image plane [S3]. Alternatively, for general transparency, voxels may be sorted by depth (back-to-front or front-to-back) [S4, unofficial].
    *   Store the sorted voxel positions in $A_{pos}$ [S1, S3].
    *   Compute and store cumulative histogram values in $A_{hist}$ [S1, S3].
2.  **Projection:**
    *   Iterate through each voxel $v$ in the sorted array $A_{pos}$ [S1, S3].
    *   Project the voxel center onto the 2D image plane using the viewing transformation matrix [S4, unofficial].
    *   Convert the projected coordinates to integer pixel indices in the image plane buffer [G].
3.  **Accumulation:**
    *   **For MIP:** Write the voxel's grey value directly to the pixel in $I$, overwriting any previous value [S3]. This relies on the low-to-high value sorting order [S3].
    *   **For General Transparency:** Accumulate color and opacity at the pixel location, overlapping new values with currently accumulated colors [S2, unofficial]. This requires a specific traversal order (back-to-front or front-to-back) to ensure correct visibility [S4, unofficial].
4.  **Completion:**
    *   After all voxels in $A_{pos}$ are processed, the image plane $I$ contains the final rendered result [S1, S3].

**Formulas:**
*   **Projection:** $P_{2D} = M_{view} \cdot P_{3D}$, where $P_{3D}$ is the voxel center in world space and $M_{view}$ is the viewing matrix [S4, unofficial].
*   **MIP Accumulation:** $I[p_x, p_y] = V[x, y, z]$ when processed in low-to-high value order, which effectively computes the maximum without explicit comparison operations [S3].

**Parameters:**
*   **Interesting Voxels:** Defined as non-zero grey values [S1].
*   **Sorting Order:** Low-to-high for MIP [S3]; Back-to-front or Front-to-back for transparency [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Arbitrary Order:** If voxels are projected in arbitrary order without value sorting or depth buffering, the correct image is not guaranteed. The later projected voxel prevails, even if it is farther from the image plane [S4, unofficial].
*   **Undersampling:** For non-axial views, holes may form due to undersampling. A continuous function must be reconstructed using morphological sampling, followed by a morphological closing of the projection images [S1].
*   **Zero Voxels:** Including zero voxels increases processing time significantly without contributing to MIP results. They should be deleted [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def per_voxel_projection_mip(volume, view_matrix, image_width, image_height):
    """
    Renders a Maximum Intensity Projection (MIP) using per-voxel projection.
    Assumes volume is a 3D array with .width, .height, .depth attributes.
    """
    # Step 1: Filter and Sort
    interesting_voxels = []
    for z in range(volume.depth):
        for y in range(volume.height):
            for x in range(volume.width):
                val = volume[z][y][x]
                if val != 0:
                    interesting_voxels.append((x, y, z, val))
    
    # Sort by value ascending (low to high) so higher values overwrite lower ones
    interesting_voxels.sort(key=lambda voxel: voxel[3])
    
    # Initialize image plane with minimum possible value (e.g., 0)
    image_plane = [[0] * image_width for _ in range(image_height)]
    
    # Step 2 & 3: Project and Accumulate
    for (x, y, z, val) in interesting_voxels:
        # Compute 3D position (assuming unit spacing and origin at 0,0,0)
        pos_3d = [x, y, z, 1.0]
        
        # Apply view matrix to get clip space, then perspective divide for NDC
        clip_pos = mat_vec_mul(view_matrix, pos_3d)
        
        if clip_pos[3] == 0:
            continue
            
        ndc_x = clip_pos[0] / clip_pos[3]
        ndc_y = clip_pos[1] / clip_pos[3]
        
        # Convert NDC [-1, 1] to pixel coordinates [0, W/H]
        px = int((ndc_x + 1.0) * 0.5 * image_width)
        py = int((1.0 - (ndc_y + 1.0) * 0.5) * image_height)
        
        # Check bounds
        if 0 <= px < image_width and 0 <= py < image_height:
            # Overwrite with current value (due to low-to-high sorting, this is effectively max)
            image_plane[py][px] = val
            
    return image_plane

def mat_vec_mul(M, v):
    """Multiplies a 4x4 matrix M by a 4-element vector v."""
    res = [0.0, 0.0, 0.0, 0.0]
    for i in range(4):
        acc = 0.0
        for j in range(4):
            acc += M[i][j] * v[j]
        res[i] = acc
    return res
```

## Subtopics

### [Object-order Binary Volume Projection](6605-object-order-binary-volume-projection.md)
Object-order Binary Volume Projection is an early forward-mapping technique for rendering binary volumes, where voxels with a value of one are projected onto the image plane in back-to-front order to ensure correct occlusion without a Z-buffer. It differs from its sibling [Per-voxel Projection (Object-order)](1816-per-voxel-projection-object-order.md) by strictly restricting the input to binary data and relying on traversal order rather than a depth buffer to resolve visibility. Unlike later object-order methods like splatting, it does not reconstruct continuous density functions or handle gray-scale values.

### [Front-to-Back Object-Order Projection](11222-front-to-back-object-order-projection.md)
Front-to-Back Object-Order Projection is a volume rendering technique that projects voxels from a 3D dataset onto a 2D image plane by traversing them in increasing order of distance from the viewer. It solves the problem of rendering semitransparent materials in object-order by ensuring that voxels are composited in the correct viewing order, allowing light to pass through materials sequentially. It is distinguished from the [Back-to-Front Rendering](12692-back-to-front-rendering.md) variant by its traversal direction: FTB starts at the nearest voxels and moves away, whereas BTF starts farthest and moves toward the viewer.

### [Quantized Voxel Projection](23971-quantized-voxel-projection.md)
Quantized Voxel Projection is an object-order volume rendering algorithm for orthographic projections that accelerates voxel projection by quantizing voxel positions using precomputed lookup tables. It reduces the computational cost of determining which pixels a voxel projects onto, requiring only one addition and one addressing instruction per projected pixel in the best case. Unlike shear-warp rendering, it avoids blurring artifacts from resampling and artifacts from treating voxels as faces, while maintaining higher image quality than one-ray-per-voxel methods.

### Voxel-projection with ray refinement
Voxel-projection with ray refinement augments voxel-projection methods with ray refinement [S5, unofficial]. An initial object-order projection generates a coarse approximation, followed by selective image-order ray casting to refine high-contribution regions [S5, unofficial]. The steps are: 1. Perform initial object-order projection (e.g., using splatting) to generate coarse approximation [S5, unofficial]. 2. Perform selective image-order ray casting to refine high-contribution regions [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of non-zero voxels, plus the cost of sorting $O(N \log N)$ if value-sorted [S1, S3].
*   **Memory Complexity:** $O(N)$ to store the value-sorted array and histogram [S1, S3].
*   **Measured Performance:** In experiments, substantial reduction (sometimes more than 95%) in the amount of voxels to be processed was obtained by filtering zero voxels [S1].
*   **Strengths:** Allows compression domain rendering because MIP can be directly carried out on value-sorted array format without full 3-D reconstruction [S1]. Avoids expensive read-compare-write GPU cycles for MIP [S3].
*   **Limitations:** Holes may form for non-axial views due to undersampling, requiring morphological closing [S1]. Arbitrary projection order leads to incorrect visibility [S4, unofficial].
*   **When to use:** When rendering MIP or when the volume is sparse and can be efficiently filtered and sorted [S1, S3].
*   **When not to use:** When high accuracy for complex lighting or non-MIP compositing is required without hybrid refinement, as the method relies on direct discrete voxel projection rather than ray-based integration [S5, unofficial].

## Background
Per-voxel projection is an object-order rendering technique, also known as forward rendering or object space rendering [S4, unofficial]. The first object-order algorithm reported in literature was a rendering method presented by Upson and Keeler [93], which processed all voxels in front-to-back order and accumulated values for pixels iteratively, similar to early image-order methods aimed at binary volumes [S4, unofficial]. The specific optimization of using value-sorted arrays for MIP was discussed in the context of morphological pyramids [S1, S3].

## Sources
[S1] Comparison of Morphological Pyramids for Multiresolution MIP Volume Rendering, https://doi.org/10.2312/vissym/vissym02/061-070, fetched 2026-10-29
[S2] Direct rendering of multiresolution decomposed volume data., https://doi.org/10.82465/4870, fetched 2026-10-26 (unofficial)
[S3] Multiresolution MIP Rendering of Large Volumetric Data Accelerated on Graphics Hardware, https://doi.org/10.2312/vissym/eurovis07/243-250, fetched 2026-10-26
[S4] Medical Volume Rendering Techniques, https://arxiv.org/pdf/1802.07710v1, fetched 2026-10-27 (unofficial)
[S5] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
