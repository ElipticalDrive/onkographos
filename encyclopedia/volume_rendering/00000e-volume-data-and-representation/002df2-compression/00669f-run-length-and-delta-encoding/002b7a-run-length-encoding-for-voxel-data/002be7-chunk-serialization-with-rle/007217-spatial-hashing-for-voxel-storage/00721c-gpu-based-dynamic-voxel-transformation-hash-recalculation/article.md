# GPU-based Dynamic Voxel Transformation & Hash Recalculation
## Overview
This method enables real-time transformation of dynamic voxel scenes by storing original voxel positions independently in GPU memory, applying per-object transformation matrices on the GPU, and recalculating the spatial hash table for the transformed positions in real-time [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Input:** Original voxel positions (stored as integers in GPU memory) and a per-object transformation matrix [S1, unofficial].
*   **Output:** An updated spatial hash table mapping transformed voxel positions to their attributes, valid for the current frame [S1, unofficial].

**Data Structures:**
1.  **Original Voxel Buffer:** A GPU buffer storing the original integer coordinates $(x, y, z)$ of all voxels for each object [S1, unofficial].
2.  **Transformation Matrix Buffer:** A GPU buffer storing the transformation matrix for each object [S1, unofficial].
3.  **Spatial Hash Table:** A hash table mapping integer voxel coordinates to attributes [S1, unofficial].

**Steps:**
1.  **Transform Voxels on GPU:** For each object, launch a GPU kernel that reads the original voxel positions from the Original Voxel Buffer and the object's transformation matrix [S1, unofficial].
2.  **Apply Transformation:** For each voxel at original position $\mathbf{p}_{orig} = (x, y, z, 1)^T$, compute the transformed position $\mathbf{p}_{trans} = M \cdot \mathbf{p}_{orig}$, where $M$ is the transformation matrix [S1, unofficial].
3.  **Round to Integer Grid:** Convert the resulting floating-point position $\mathbf{p}_{trans}$ to integer grid coordinates $\mathbf{p}_{int} = (\lfloor x_{trans} \rceil, \lfloor y_{trans} \rceil, \lfloor z_{trans} \rceil)$ using nearest-integer rounding [S1, unofficial].
4.  **Recalculate Spatial Hash:** Immediately after transformation, rebuild the spatial hash table by iterating through all transformed voxel positions $\mathbf{p}_{int}$ and inserting them into the hash table with their corresponding attributes [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def transform_and_rehash_kernel(original_voxels, transform_matrix, object_id):
    transformed_voxels = []
    for voxel in original_voxels:
        p_orig = (voxel[0], voxel[1], voxel[2], 1.0)
        p_trans = (
            transform_matrix[0][0]*p_orig[0] + transform_matrix[0][1]*p_orig[1] + transform_matrix[0][2]*p_orig[2] + transform_matrix[0][3]*p_orig[3],
            transform_matrix[1][0]*p_orig[0] + transform_matrix[1][1]*p_orig[1] + transform_matrix[1][2]*p_orig[2] + transform_matrix[1][3]*p_orig[3],
            transform_matrix[2][0]*p_orig[0] + transform_matrix[2][1]*p_orig[1] + transform_matrix[2][2]*p_orig[2] + transform_matrix[2][3]*p_orig[3]
        )
        p_int = (round(p_trans[0]), round(p_trans[1]), round(p_trans[2]))
        transformed_voxels.append(p_int)
    hash_table = {}
    for p_int in transformed_voxels:
        hash_table[p_int] = (object_id, p_int)
    return transformed_voxels, hash_table
```

**Parameters:**
*   **Transformation Matrix:** $4 \times 4$ matrix including translation, rotation, and scaling [S1, unofficial].
*   **Rounding Mode:** Nearest-integer rounding maps floating-point positions to integer grid cells [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision Loss:** Transforming already-transformed integer positions leads to rounding errors and holes [S1, unofficial]. The method avoids this by always transforming from the original integer positions [S1, unofficial].
*   **Hash Collisions:** The spatial hash table must handle collisions efficiently [S1, unofficial]. The sources do not specify the collision resolution strategy [S1, unofficial].
*   **Performance:** The transformation and hash recalculation for an object take a few milliseconds [S1, unofficial].

## Subtopics

### [GPU-based Dynamic Voxel Transformation with Spatial Hashing](24027-gpu-based-dynamic-voxel-transformation-with-spatial-hashing.md)
This variant enables real-time transformation of dynamic voxel scenes by storing original voxel meshes independently in GPU memory, applying per-object transformation matrices on the GPU, and recalculating a perfect spatial hash table for the transformed positions in real-time. It distinguishes itself from static spatial hashing by avoiding precision loss from transforming already-transformed integer positions, and from octrees and uniform grids by offering $O(1)$ lookup times with significantly lower memory overhead for sparse data. It is chosen when dynamic scene updates require fast lookups without the memory cost of dense grids.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** The transformation and hash recalculation for an object take a few milliseconds [S1, unofficial].
*   **Scaling:** Not given in the sources [S1, unofficial].
*   **Strengths:** Avoids precision loss by transforming from original positions; supports dynamic scenes; offers $O(1)$ lookup times [S1, unofficial].
*   **Limitations:** Requires real-time hash recalculation, which can be computationally expensive for large scenes; precision loss if not implemented correctly [S1, unofficial].
*   **When to use:** When dynamic scene updates require $O(1)$ lookup times with lower memory overhead than octrees or uniform grids [S1, unofficial].

## Background
This method was described by Ken Silverman in the context of real-time voxel raytracing [S1, unofficial]. It addresses the challenges of transforming dynamic voxel scenes on the GPU while maintaining the efficiency of spatial hashing for voxel lookup [S1, unofficial].

## Sources
[S1] Forum archive / Ken Silverman / Real-time voxel raytracing, in development.., https://www.jonof.id.au/forum/topic-1433.html, fetched 2026-10-26 (unofficial)
