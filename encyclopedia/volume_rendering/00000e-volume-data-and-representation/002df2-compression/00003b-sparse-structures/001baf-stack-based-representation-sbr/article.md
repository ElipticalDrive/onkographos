# Stack-Based Representation (SBR)
Also called: Stacks
## Overview
Stack-Based Representation (SBR) is a sparse volumetric data structure that decomposes a voxel grid into vertical columns (stacks), compressing each column via run-length encoding of attribute values along the depth axis [S1, unofficial]. It solves the memory inefficiency of dense voxel grids for layered datasets by exploiting vertical coherence, storing only the transitions in attribute values rather than individual voxels [S1, unofficial]. Unlike sibling sparse structures like Octrees or Hash Grids that subdivide space based on occupancy or geometric complexity, SBR is restricted to vertical layering, making it optimal for datasets with strong anisotropy (e.g., terrain, geological strata) but unsuitable for general 3D volumes with arbitrary internal structures [S1, 1113-quadstack.md, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A voxel grid $V$ of resolution $w \times h \times d$, where each voxel $v_{x,y,z}$ stores one or more attributes (e.g., density, color, material type) [S1, unofficial].
- Output: A set $S$ of vertical stacks, where each stack $S_{x,y}$ represents the column of voxels at spatial position $(x,y)$ [S1, unofficial].

**Data Structures:**
Each stack $S_{x,y}$ is represented as a sequence of intervals $i_1, i_2, \dots, i_n$ sorted by height [S1, unofficial].
An interval $i_k$ is a tuple $\langle a_k, h_k \rangle$:
- $a_k$: The attribute value shared by all voxels in the interval [S1, unofficial].
- $h_k$: The ending z-index (1-based) of the interval [S1, unofficial].

The spatial extent of interval $i_k$ covers voxels from $z = 1 + h_{k-1}$ to $z = h_k$ [S1, unofficial]. For the first interval ($k=1$), $h_0$ is assumed to be 0 [S1, unofficial].

**Formulas:**
The stack is the union of voxels in the column:
$$S_{x,y} \cong V_{x,y} = \bigcup_{i=1}^d v_{x,y,i}$$

An interval $i_k$ covers the voxels with identical attribute $a_k$:
$$i_k \cong \bigcup_{i=1+h_{k-1}}^{h_k} v_{x,y,i}$$

Intervals are sorted such that $h_k < h_{k+1}$ for all $1 \le k \le n$ [S1, unofficial].

**Algorithm:**
1. Iterate through every spatial position $(x,y)$ in the grid dimensions $w \times h$ [S1, unofficial].
2. For each column $(x,y)$, iterate through the depth $z$ from $1$ to $d$ [S1, unofficial].
3. Identify maximal contiguous segments of voxels where the attribute value remains constant [S1, unofficial].
4. For each segment, record the attribute value $a$ and the ending z-index $h$ as an interval $\langle a, h \rangle$ [S1, unofficial].
5. Store the sequence of intervals for the stack $S_{x,y}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_sbr(voxel_grid, width, height, depth):
    """
    voxel_grid: 3D array [width][height][depth] storing attribute values.
    Returns: dict mapping (x, y) to list of intervals.
    """
    stacks = {}
    
    for x in range(width):
        for y in range(height):
            intervals = []
            current_attr = None
            
            # Iterate through depth z from 1 to depth
            for z in range(1, depth + 1):
                attr = voxel_grid[x][y][z - 1] # 0-indexed array access
                
                # If attribute changes or we reach the end of the column
                if attr != current_attr or z == depth:
                    if current_attr is not None:
                        # Record the interval ending at z-1
                        # h_k matches the formula's 1-based ending index
                        h_k = z - 1
                        intervals.append((current_attr, h_k))
                    
                    # Start new segment
                    current_attr = attr
            
            stacks[(x, y)] = intervals
            
    return stacks
```

**Parameters and Edge Cases:**
- **Attribute Type:** The method assumes discrete attribute values for run-length encoding, as layers are defined as maximal sets of connected voxels with a constant value for a given attribute [S1, unofficial].
- **Empty Space:** If a column is entirely empty, it may be represented by a single interval with a specific "empty" attribute or omitted entirely if the parent structure supports sparsity [G].
- **Precision:** Heights $h_k$ must be stored with sufficient bits to represent the maximum depth $d$ [G].

## Subtopics

### [QuadStack](1113-quadstack.md)
Organizes stacks into a quadtree to compress regions with identical interval sequences, achieving higher compression for datasets with spatially coherent layer topologies.

### [Group of Stacks (gstack)](1169-group-of-stacks-gstack.md)
Groups spatially adjacent stacks with identical attribute sequences into rectangular regions, storing geometry as non-intersecting heightfields for separate compression.

### [Stack-Based Terrain Representation (SBRT)](15717-stack-based-terrain-representation-sbrt.md)
Generalizes heightmaps for 3D terrain, using 1D-like structures to favor prefetching and caching, solving the limitations of 2.5D DEMs for complex structures like caves.

## Operating characteristics
- **Time Complexity:** Construction is $O(n)$, where $n = w \times h \times d$, as each voxel is processed exactly once [S1, unofficial].
- **Parallelism:** Construction is embarrassingly parallel because stack construction for $(x,y)$ does not depend on neighboring stacks [S1, unofficial].
- **Memory:** Memory usage depends on the number of layer transitions per column [S1, unofficial].
- **Strengths:** Extremely efficient for layered data; simple construction; direct rendering support via stack traversal [S1, 1113-quadstack.md, unofficial].
- **Limitations:** Cannot represent arbitrary 3D structures (e.g., overhangs, caves) within a single stack without complex interval management; compression degrades if vertical coherence is low [S1, 1113-quadstack.md, unofficial].

## Background
The Stack-Based Representation was introduced as a method for decomposing voxel grids into vertical stacks and compressing them via run-length encoding [S1, unofficial]. It is primarily used for layered volumetric datasets where vertical coherence is high [S1, 1113-quadstack.md, unofficial].

## Sources
[S1] QuadStack: An Efficient Representation and Direct Rendering of Layered Datasets | DCGI, https://dcgi.fel.cvut.cz/publications/2021/graciano-tvcg-quadstack/, fetched 2026-10-29 (unofficial)
