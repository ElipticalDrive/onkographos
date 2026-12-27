# Normal-Based Sign Determination
## Overview
Normal-Based Sign Determination assigns the sign of a Signed Distance Field (SDF) value at a query point by evaluating the dot product between the vector from the closest surface point to the query point and the surface normal at that point [S1, unofficial]. It is distinguished from Depth Buffer Sign Determination by its ability to handle meshes with holes, though it is prone to cone-shaped artifacts on meshes with inconsistent triangle orientations [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Input: A query point $P$, a set of nearby surface points $\{C_i\}$ and their corresponding normals $\{N_i\}$, and the parameter `normal_sample_count` [S1, unofficial].
- Output: The SDF sign ($+1$ for outside, $-1$ for inside) [G].

**Data Structures:**
- Not given in the sources.

**Steps:**
1. For each of the `normal_sample_count` nearby surface points, compute the dot product between the vector from the surface point to the query point and the surface normal [S1, unofficial].
2. Assign a vote of $+1$ if the dot product is positive, and $-1$ if negative [G].
3. Aggregate the votes and determine the final sign by majority vote [S1, unofficial].

**Formulas:**
For each sampled point $i$, the dot product is $D_i = (P - C_i) \cdot N_i$, where $P$ is the query point, $C_i$ is the $i$-th nearby surface point, and $N_i$ is its surface normal [S1, unofficial]. The sign vote is $+1$ if $D_i > 0$, otherwise $-1$ [G]. The final sign is determined by majority vote of the collected signs [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def determine_sign_normal(query_point, surface_points, surface_normals, normal_sample_count=11):
    votes = 0
    for i in range(normal_sample_count):
        point = surface_points[i]
        normal = surface_normals[i]
        # Vector from surface point to query point
        vec_to_query = [query_point[j] - point[j] for j in range(3)]
        # Dot product with surface normal
        dot = sum(v * n for v, n in zip(vec_to_query, normal))
        votes += 1 if dot > 0 else -1
    return 1 if votes > 0 else -1
```

**Parameters:**
- `normal_sample_count`: Number of nearby surface points to check when using `sign_method='normal'`. The sign is determined by majority vote. Default value is 11 [S1, unofficial].

**Edge Cases and Pitfalls:**
- Cone-shaped artifacts appear in the SDF volume, especially when the mesh contains tiny triangles facing differently than surrounding areas [S1, unofficial].
- Increasing `normal_sample_count` does not mitigate these artifacts [S1, unofficial].
- Mesh smoothing does not resolve the artifacts [S1, unofficial].
## Subtopics

### [Depth Buffer Sign Determination](16360-depth-buffer-sign-determination.md)
Depth Buffer Sign Determination determines the inside/outside sign of SDF voxel corners by projecting them into camera space and comparing their depth against a rendered depth buffer of the surface. It differs from sibling methods like Normal-Based Sign Determination by relying on geometric occlusion rather than surface normals, thereby avoiding bubble artifacts caused by noisy normals or tiny triangles. However, it is less accurate and fails on non-watertight geometry.

## Operating characteristics
- Strengths: Works better for meshes with holes compared to the depth method [S1, unofficial].
- Limitations: Produces cone-shaped artifacts in the SDF volume, especially with tiny triangles facing different directions [S1, unofficial].
- Performance: The method is part of a pipeline that can process about 60% of meshes in the ShapeNet dataset [S1, unofficial].
- Usage: Use when the mesh has holes and depth-based methods fail; try the alternative method if results are unusable [S1, unofficial].
## Background
This method is part of the `mesh_to_sdf` library by marian42, which provides approximate methods for generating SDFs from meshes [S1, unofficial].
## Sources
[S1] mesh_to_sdf, https://github.com/marian42/mesh_to_sdf, fetched 2026-10-28 (unofficial)
