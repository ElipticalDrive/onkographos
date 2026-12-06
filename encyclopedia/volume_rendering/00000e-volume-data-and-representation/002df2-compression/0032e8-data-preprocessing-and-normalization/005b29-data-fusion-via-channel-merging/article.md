# Data Fusion via Channel Merging

Also called: VConv Merging

## Overview
Data Fusion via Channel Merging is a preprocessing technique that merges several data channels (variables) into a single volume file for multi-variable rendering [S1, unofficial]. It solves the problem of managing separate data files for different modalities, which makes it difficult to distinguish intensity overlaps without significant user expertise in color component composition [S1, unofficial]. It sets itself apart from siblings like [Byte/Short Conversion](11742-byte-short-conversion.md) (which handles type conversion) and [Intensity/Value Range Transformation](17795-intensity-value-range-transformation.md) (which handles scaling) by physically concatenating distinct variable arrays into a single voxel structure [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Multiple source volume datasets (channels), each containing variables or modalities [S1, unofficial].
*   **Output:** A single volume file where each voxel contains a concatenated array of elements from all input channels [S2, unofficial].

**Data Structures:**
The output volume stores data in a row-major order with the z-axis as the outer loop, y as the middle, and x as the inner loop [S2, unofficial]. Each voxel stores `ne` elements, where `ne` is the total number of elements per voxel across all merged channels [S2, unofficial]. The output voxel data layout follows the sequence `[self_nelts][mv1_nelts][mv2_nelts][mv3_nelts][gradient_magnitude][hessian]` [S2, unofficial].

**Steps:**
1.  Initialize `ne = nelts`, where `nelts` is the number of elements per voxel in the primary volume [S2, unofficial].
2.  If `addG` is true, increment `ne` by 1 [S2, unofficial]. If `addH` is true, increment `ne` by 1; this requires `addG` to be true, otherwise return an error [S2, unofficial].
3.  For each input MetaVolume (`mv1`, `mv2`, `mv3`), verify that `numSubVols` matches the primary volume, then add its `nelts` to `ne` [S2, unofficial].
4.  Loop `v` from `0` to `numSubVols - 1`:
    a. Retrieve dimensions `sx`, `sy`, `sz` [S2, unofficial].
    b. Point `d0` to the primary volume's `currentData`, and `d1`, `d2`, `d3` to the input MetaVolumes' `currentData` if present [S2, unofficial].
    c. Allocate `d` of size `sx * sy * sz * ne` [S2, unofficial].
    d. Triple loop `i` (z) from `0` to `sz-1`, `j` (y) from `0` to `sy-1`, `k` (x) from `0` to `sx-1`:
        i. Initialize `offs = 0` [S2, unofficial].
        ii. For `e` from `0` to `nelts - 1`: `d[i*sx*sy*ne + j*sx*ne + k*ne + e] = d0[i*sx*sy*nelts + j*sx*nelts + k*nelts + e]` [S2, unofficial].
        iii. `offs += nelts` [S2, unofficial].
        iv. Copy `mv1`, `mv2`, `mv3` data similarly into `d` using their respective `nelts` and offsets [S2, unofficial].
    e. Store `d` as `tv->currentData` [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def merge_channels(primary_mv, additional_mvs, add_g=False, add_h=False):
    """
    Merges multiple MetaVolumes into a single volume.
    primary_mv: The first MetaVolume object.
    additional_mvs: List of additional MetaVolume objects (up to 3).
    add_g: Boolean flag to append gradient magnitude.
    add_h: Boolean flag to append Hessian. Requires add_g=True.
    """
    # 1. Calculate total elements per voxel (ne)
    ne = primary_mv.nelts
    if add_g:
        ne += 1
    if add_h:
        if not add_g:
            raise ValueError("Hessian addition requires gradient data (add_g must be true)")
        ne += 1
    for mv in additional_mvs:
        if mv.numSubVols != primary_mv.numSubVols:
            raise ValueError("Input volumes must have the same number of sub-volumes")
        ne += mv.nelts

    output_data = []
    num_sub_vols = primary_mv.numSubVols

    for v in range(num_sub_vols):
        sx, sy, sz = primary_mv.get_dimensions(v)
        d0 = primary_mv.get_current_data(v)
        sources = [d0] + [mv.get_current_data(v) for mv in additional_mvs]

        # Allocate output buffer: size sx * sy * sz * ne
        d = [0] * (sx * sy * sz * ne)

        # Triple loop: i(z), j(y), k(x)
        for i in range(sz):
            for j in range(sy):
                for k in range(sx):
                    offs = 0
                    # Copy primary volume data
                    for e in range(primary_mv.nelts):
                        d[i*sx*sy*ne + j*sx*ne + k*ne + e] = d0[i*sx*sy*primary_mv.nelts + j*sx*primary_mv.nelts + k*primary_mv.nelts + e]
                    offs += primary_mv.nelts

                    # Copy additional MetaVolumes data
                    for src_data in sources[1:]:
                        src_nelts = src_data.nelts
                        for e in range(src_nelts):
                            d[i*sx*sy*ne + j*sx*ne + k*ne + offs + e] = src_data[i*sx*sy*src_nelts + j*sx*src_nelts + k*src_nelts + e]
                        offs += src_nelts

                    # Gradient/hessian data placement not specified in sources [G]

        output_data.append(d)
    return output_data
```

**Parameters:**
*   `addG`: Boolean. If true, gradient magnitude is appended. Default: False [S2, unofficial].
*   `addH`: Boolean. If true, Hessian is appended. Default: False [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Bricked Volumes:** Gradient and Hessian computations are disabled for multi-subvolume (bricked) volumes [S2, unofficial]. The implementation warns that gradients will be incorrect at brick boundaries and skips these calculations if `numSubVols != 1` [S2, unofficial].
*   **Dependency:** Hessian data cannot be added without gradient data [S2, unofficial].

## Subtopics

### MetaVolume Merging with Element Concatenation
A specific implementation of channel merging that combines up to four MetaVolumes into a single volume by concatenating per-voxel data elements (e.g., scalar + gradient + hessian) into a unified data layout [S2, unofficial]. It sets itself apart by explicitly supporting the concatenation of derived fields like gradients and Hessians alongside raw scalar data [S2, unofficial]. Choose this variant when you need to render multi-variable volumes that require derivative information for shading or feature enhancement, and your data is not bricked [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the total number of voxels and the number of channels being merged ($O(V \cdot C)$), where $V$ is the voxel count and $C$ is the number of channels [S2, unofficial].
*   **Memory Complexity:** Scales linearly with the number of merged channels and the elements per voxel [S2, unofficial].
*   **Strengths:** Consolidates multiple channels into a single file for multi-variable rendering [S1, unofficial].
*   **Limitations:** Gradient and Hessian computations are disabled for multi-subvolume (bricked) volumes due to boundary artifacts [S2, unofficial].
*   **When to use:** When rendering multi-variable data where channels are spatially aligned and need to be processed together [S1, unofficial].
*   **When not to use:** When working with bricked volumes that require accurate gradient information [S2, unofficial].

## Background
The concept was introduced in the context of the IEEE Visualization 2004 Contest, specifically within the "Cave" software suite [S1, unofficial]. It was developed to address the challenges of exploring multi-variable volume datasets where different modalities overlap in intensity space, making it difficult for users to interpret combined colors without extensive experience [S1, unofficial]. The method utilizes the `VConv` command-line tool from the Virvo software suite to perform the merging [S1, unofficial].

## Sources
[S1] IEEE Visualization 2004 Contest: User Friendly Volume Data Set Exploration in the Cave, http://web.eng.ucsd.edu/~jschulze/projects/vis04-contest/, fetched 2026-10-28 (unofficial)
[S2] ouyting/simian-spacemonkey, https://github.com/ouyting/simian-spacemonkey, fetched 2026-10-27 (unofficial)
