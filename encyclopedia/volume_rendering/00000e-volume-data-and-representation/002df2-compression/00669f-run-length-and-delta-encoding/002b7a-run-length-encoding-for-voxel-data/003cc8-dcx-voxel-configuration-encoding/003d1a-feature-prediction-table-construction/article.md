# Feature Prediction Table Construction


## Overview
Feature Prediction Table Construction builds a compact data structure that maps the occupancy values of a voxel's local context (neighboring voxels) to a predicted occupancy value for a target voxel [S1]. It reduces redundancy in voxelized geometry by enabling context-aware prediction, where only the residual between the predicted and true occupancy is encoded [S1]. It differs from Sparse Voxel Octree (SVO) approaches by modeling prediction contexts at full grid resolution rather than using local contexts of SVO nodes at different resolutions [S1].

## How it works
**Inputs:** A binary voxel grid representing object geometry.
**Outputs:** Feature prediction tables mapping context configurations to predicted occupancy values [S1].

**Data Structures:**
- **Index:** A sequence of context voxels' binary occupancies forming an integer index into the prediction table [S1]. If the context consists of $N$ voxels, the index is an integer in $[0, 2^N - 1]$ [G].
- **Value:** The predicted occupancy (0 or 1) for the target voxel [S1].

**Steps:**
1. **Context Definition:** Define a prediction context for a target voxel as a specific arrangement of nearby voxels with already known occupancy values [S1].
2. **Statistical Analysis:** Iterate through the entire voxel grid. For every unique combination of context voxel occupancies, identify all target voxels sharing this configuration and count the frequency of their actual occupancy values (0 and 1) [S1].
3. **Table Population:** Determine the more frequent occupancy value for each context combination and store it as the prediction for that context index in the feature prediction table [S1].
4. **Multi-level Construction:** Repeat the process for multiple levels, using uniformly spaced key voxels to predict intermediate voxels, creating a hierarchy of prediction tables [S1].
5. **Storage:** Store the sequence of context voxels' binary occupancies as the index into the prediction table, allowing compact storage in the output stream [S1].

**Parameters:**
- **Context Size/Arrangement:** Not explicitly defined in the sources [S1].
- **Number of Levels:** Not explicitly defined; the method employs multi-level context-aware prediction [S1].

**Edge Cases and Pitfalls:**
- **Ties:** If occupancy values 0 and 1 are equally frequent for a context, the sources do not specify a tie-breaking rule [S1].
- **Rare Contexts:** If a context combination appears very rarely, the statistical majority might be misleading; the sources do not specify a minimum frequency threshold or smoothing technique [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def construct_feature_prediction_table(voxel_grid, context_offsets):
    """
    Construct a feature prediction table by statistical analysis of a voxel grid.
    
    Args:
        voxel_grid: 3D numpy array of binary occupancy values (0 or 1).
        context_offsets: List of (dz, dx, dy) tuples defining relative positions of context voxels.
                         The target voxel is at (0, 0, 0).
    
    Returns:
        prediction_table: List of predicted occupancy values indexed by context configuration.
    """
    num_context = len(context_offsets)
    table_size = 1 << num_context
    prediction_table = [0] * table_size
    counts = [[0, 0] for _ in range(table_size)]
    
    # Iterate through all valid target voxel positions
    for z in range(voxel_grid.shape[0]):
        for x in range(voxel_grid.shape[1]):
            for y in range(voxel_grid.shape[2]):
                # Extract context values
                context_vals = []
                for dz, dx, dy in context_offsets:
                    nz, nx, ny = z + dz, x + dx, y + dy
                    # Handle boundaries: sources do not specify padding strategy [G]
                    if 0 <= nz < voxel_grid.shape[0] and 0 <= nx < voxel_grid.shape[1] and 0 <= ny < voxel_grid.shape[2]:
                        context_vals.append(voxel_grid[nz, nx, ny])
                    else:
                        context_vals.append(0)
                
                # Compute context index
                index = 0
                for i, val in enumerate(context_vals):
                    index |= (val << i)
                
                # Count target occupancy
                target_occ = voxel_grid[z, x, y]
                counts[index][target_occ] += 1
        
    # Determine most frequent occupancy for each context index
    for index in range(table_size):
        c0, c1 = counts[index]
        # Tie-breaking: sources do not specify; default to 0 [G]
        prediction_table[index] = 1 if c1 > c0 else 0
            
    return prediction_table
```

## Subtopics

### Context Collapsing via Canonical Rotation
A technique to normalize the context used for encoding a voxel's occupancy by selecting a canonical rotation ($\alpha \in \{0, \pi/2, \pi, 3\pi/2\}$) that maximizes a weighted score of the surrounding context matrix, reducing context entropy by mapping rotated variants to a single canonical representation [S2]. It is used in Bounding Volume Lossless (BVL) encoding for voxelized point clouds, where the context is derived from Reference (R), Known (K), and Predicted (P) images [S2]. Choose this when rotational symmetry in the local context can be exploited to reduce the number of unique context labels [S2].

**Definition:**
Context collapsing normalizes the context by finding the rotation angle $\alpha$ that yields the maximum weighted score $W(A_\alpha)$ for the context matrix $A$ [S2].

**Steps:**
1. Form a 3x3 matrix $A$ from the sum of the Reference (R) and Known (K) images around the current pixel $(z, x)$ [S2].
2. For each rotation angle $\alpha \in \{0, \pi/2, \pi, 3\pi/2\}$, rotate matrix $A$ around its center pixel to produce matrix $A_\alpha$ [S2].
3. Compute a weighted score $W(A_\alpha)$ for each rotated matrix [S2].
4. Select the rotation angle $\alpha^*$ that yields the maximum weighted score $W(A_\alpha)$ [S2].
5. Store mappings from original matrix $A$ to $\alpha^*$ and from original context index $I^*$ to canonical index, realized as look-up tables [S2].
6. Rotate the second context matrix $B$ (formed from the Predicted (P) image) by the selected angle $\alpha^*$ to produce $B'$ [S2].
7. Construct the final normalized context $\zeta$ using the canonical representations of $A'$ and $B'$ as $\zeta = (I(A'), J(B'))$ [S2].

**Formula:**
$$ W(A) = \sum_{k=0}^{8} v_k \cdot 3^k $$
where $v$ is the vector $[A_{00}, A_{01}, A_{10}, A_{02}, A_{11}, A_{20}, A_{12}, A_{21}, A_{22}]$ representing the 3x3 matrix elements in row-major order [S2].

## Operating characteristics
**Time and Memory Complexity:**
- **Memory:** Proportional to the number of unique context configurations. For a context of $N$ voxels, the table size is $2^N$ entries [S1].
- **Construction Time:** Not explicitly defined in the sources [S1].

**Measured Performance:**
- The method achieved a 15.6% and 12.8% reduction of storage size with respect to plain PSVO on synthetic and real tree datasets, respectively [S1].
- An average 11% improvement of storage space was achieved on a general set of diverse voxelized objects [S1].
- In the context of BVL encoding, the method contributes to competitive rate-distortion performance, with average rates around 1.17–1.20 bpv on MVUB and 8i datasets, comparable to or better than TMC13 and P(PNI) [S2].

**Strengths and Limitations:**
- **Strengths:** Efficient and parallelizable, suitable for GPU execution [S1]. Reduces redundancy by exploiting local structural patterns [S1].
- **Limitations:** Requires statistical analysis of the object's voxel grid [S1].

**When to Use:**
- Use for voxelized models with high redundancy and local structural patterns, such as tree models or point clouds [S1].
- Use when parallel encoding/decoding is required [S1].

## Background
The method was introduced in the context of efficient encoding and decoding of voxelized models for machine learning-based applications, particularly focusing on voxelized tree models from synthetic models and LiDAR point clouds [S1]. It builds on the concept of pointerless sparse voxel octrees (PSVO) and aims to improve their efficiency through context-based prediction [S1]. The context collapsing technique is part of the Bounding Volume Lossless (BVL) encoder for voxelized point clouds geometry, which refines bounding volumes to improve compression [S2].

## Sources
[S1] Efficient Encoding and Decoding of Voxelized Models for Machine Learning-Based Applications, https://doi.org/10.1109/access.2025.3526202, fetched 2026-10-27
[S2] Refining The Bounding Volumes for Lossless Compression of Voxelized Point Clouds Geometry, https://doi.org/10.1109/icip42928.2021.9506767, fetched 2026-10-26
