# Boundary Geometry Classification


## Overview
Boundary Geometry Classification ensures neighbor-based culling applies only to geometry on voxel cell boundary planes, leaving internal geometry of complex blocks untouched [S1, unofficial]. It classifies a polygon as a boundary polygon when all its vertices lie on the same cell boundary plane within a small tolerance [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A set of polygon vertices ($V$), the axis ($a$) and coordinate ($p$) defining the candidate boundary plane, and a tolerance value ($\epsilon$) [S1, unofficial].
- **Output:** A boolean indicating whether the polygon lies on the boundary plane [S1, unofficial].

**Data Structures:**
- Vertices are represented as 3D vectors ($Vec3$) [S1, unofficial].
- The axis is an integer index ($0, 1, 2$) corresponding to $x, y, z$ [G].
- The plane coordinate is a floating-point value [S1, unofficial].

**Steps:**
1. For each vertex $v$ in $V$, compute the absolute difference between the vertex coordinate along axis $a$ and the plane coordinate $p$ [S1, unofficial].
2. Check if this difference is less than or equal to $\epsilon$ [S1, unofficial].
3. If all vertices satisfy the condition, classify the polygon as a boundary polygon; otherwise, classify it as internal [S1, unofficial].

**Formulas:**
$$ \text{is\_boundary} = \bigwedge_{v \in V} (|v[a] - p| \le \epsilon) $$

Where:
- $V$ is the set of vertices of the polygon [S1, unofficial].
- $v[a]$ is the coordinate of vertex $v$ along axis $a$ [S1, unofficial].
- $p$ is the coordinate of the voxel cell boundary plane [S1, unofficial].
- $\epsilon$ is the small tolerance value [S1, unofficial].

**Parameters:**
- $\epsilon$: A small tolerance value used to determine if a vertex lies on the boundary plane [S1, unofficial]. Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
- Precision: Floating-point comparisons require a tolerance $\epsilon$ to account for numerical inaccuracies [S1, unofficial].
- Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def lies_on_boundary(vertices: list, axis: int, plane: float, eps: float) -> bool:
    """Classify a polygon as a boundary polygon by checking if all its vertices lie on the same cell boundary plane within a small tolerance."""
    for v in vertices:
        if abs(v[axis] - plane) > eps:
            return False
    return True
```

## Subtopics

### [Complex Face and Edge Criterion](6790-complex-face-and-edge-criterion.md)
The Complex Face and Edge Criterion is a boundary geometry classification method used to detect voxel cells containing surface pieces smaller than the current subdivision level, ensuring that neighbor-based culling does not incorrectly prune internal geometry of complex blocks. It distinguishes itself from simple homogeneity checks by identifying topological complexities—specifically, non-manifold configurations induced by multiple surface intersections on a single edge or fragmented surface patches on a face. This method serves as a prerequisite for [Boundary Geometry Classification](5435-boundary-geometry-classification.md), allowing the renderer to safely apply culling only to geometry on the voxel cell boundary planes while preserving internal complexity.

## Operating characteristics
Not given in the sources.

## Background
The method originates from face culling for voxel cubes and partial shapes, specifically as part of a pipeline that uses bitmask-based culling [S1, unofficial].

## Sources
[S1] Face Culling for Voxel Cubes and Partial Shapes, https://ogyrecdev.github.io/posts/face-culling/, fetched 2026-10-28 (unofficial)
