# Vertex-level Pruning in Mixed-Primitive Gaussian Splatting

Also called: Mixed-Primitive Vertex Pruning

## Overview
Vertex-level pruning is a refinement mechanism for Mixed-Primitive Gaussian Splatting (MP-GS) that removes redundant vertices from Gaussian triangles and lines during training to reduce storage overhead and simplify the scene representation [S1, unofficial]. Unlike standard 3D Gaussian Splatting which only performs primitive-level opacity pruning, this method dynamically downgrades primitives to lower-dimensional forms (ellipses or lines) when their vertices become geometrically degenerate [S1, unofficial]. It complements the densification and splitting operations of the base framework, ensuring that complex primitives are not retained where simpler shapes suffice [S1, unofficial].

## How it works
**Inputs and Outputs:**
The method operates on mixed primitives (Gaussian triangles and lines) defined by their vertex coordinates $\{\boldsymbol{\mu}_k\}$ [S1, unofficial]. The output is a pruned set of primitives with reduced vertex counts [S1, unofficial].

**Data Structures:**
Each Gaussian primitive stores the coordinates of its vertices [S1, unofficial]. A Gaussian triangle primitive stores three vertices $\boldsymbol{\mu}_1, \boldsymbol{\mu}_2, \boldsymbol{\mu}_3$ [S1, unofficial]. A Gaussian line primitive stores two vertices $\boldsymbol{\mu}_1, \boldsymbol{\mu}_2$ [S1, unofficial].

**Parameters:**
*   $\omega_{dist}$: The threshold for determining if vertices are 'close'. A set of vertices is considered close if their maximum pairwise L2 distance is below this value [S1, unofficial]. Default: $0.5$ [S1, unofficial].
*   $\omega_{pear}$: The threshold for determining if Gaussian triangle vertices are collinear. Vertices are nearly collinear if the absolute value of the Pearson correlation coefficient computed from them exceeds this value [S1, unofficial]. Default: $0.9$ [S1, unofficial].

**Algorithm:**
Vertex-level pruning is triggered whenever primitive-level pruning is performed [S1, unofficial]. The process evaluates the geometric configuration of the primitive's vertices:

1.  **Triangle to Ellipse Conversion:** For a Gaussian triangle with vertices $\boldsymbol{\mu}_1, \boldsymbol{\mu}_2, \boldsymbol{\mu}_3$, calculate the maximum pairwise L2 distance:
    $$ d_{max} = \max(\|\boldsymbol{\mu}_1 - \boldsymbol{\mu}_2\|_2, \|\boldsymbol{\mu}_2 - \boldsymbol{\mu}_3\|_2, \|\boldsymbol{\mu}_3 - \boldsymbol{\mu}_1\|_2) $$
    If $d_{max} < \omega_{dist}$, the vertices are considered "close." Prune $\boldsymbol{\mu}_2$ and $\boldsymbol{\mu}_3$, converting the primitive into a Gaussian ellipse centered at $\boldsymbol{\mu}_1$ [S1, unofficial].

2.  **Triangle to Line Conversion:** If the triangle vertices are not close ($d_{max} \ge \omega_{dist}$), check for collinearity [S1, unofficial]. Compute the Pearson correlation coefficient $r$ from the coordinates of the three vertices [S1, unofficial]. If $|r| > \omega_{pear}$, the vertices are nearly collinear [S1, unofficial]. Convert the primitive into a Gaussian line [S1, unofficial].

3.  **Line to Ellipse Conversion:** For a Gaussian line with vertices $\boldsymbol{\mu}_1, \boldsymbol{\mu}_2$, calculate the L2 distance $\|\boldsymbol{\mu}_1 - \boldsymbol{\mu}_2\|_2$ [S1, unofficial]. If this distance is less than $\omega_{dist}$, prune $\boldsymbol{\mu}_2$ and reduce the primitive to a Gaussian ellipse centered at $\boldsymbol{\mu}_1$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def l2_norm(v1, v2):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(v1, v2)))

def pearson_correlation(points):
    # Computes Pearson correlation coefficient from 3D vertex coordinates [G].
    # Tries XY, XZ, and YZ projections, returning the maximum absolute correlation.
    best_r = 0.0
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        xs = [p[i] for p in points]
        ys = [p[j] for p in points]
        n = len(xs)
        mean_x = sum(xs) / n
        mean_y = sum(ys) / n
        num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
        den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
        den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
        if den_x == 0 or den_y == 0:
            continue
        r = num / (den_x * den_y)
        if abs(r) > abs(best_r):
            best_r = r
    return best_r

def vertex_level_pruning(primitive, omega_dist=0.5, omega_pear=0.9):
    """
    Prunes vertices from a mixed-primitive Gaussian splat.
    
    Args:
        primitive: Dict with 'type' ('triangle', 'line') and 'vertices' (list of coordinate lists).
        omega_dist: Threshold for vertex proximity.
        omega_pear: Threshold for collinearity.
        
    Returns:
        primitive: The potentially modified primitive.
    """
    if primitive['type'] == 'triangle':
        mu1, mu2, mu3 = primitive['vertices']
        d12 = l2_norm(mu1, mu2)
        d23 = l2_norm(mu2, mu3)
        d31 = l2_norm(mu3, mu1)
        max_dist = max(d12, d23, d31)
        
        if max_dist < omega_dist:
            primitive['type'] = 'ellipse'
            primitive['vertices'] = [mu1]
            return primitive
            
        r = pearson_correlation(primitive['vertices'])
        if abs(r) > omega_pear:
            primitive['type'] = 'line'
            primitive['vertices'] = [mu1, mu2]
            return primitive
            
    elif primitive['type'] == 'line':
        mu1, mu2 = primitive['vertices']
        dist = l2_norm(mu1, mu2)
        
        if dist < omega_dist:
            primitive['type'] = 'ellipse'
            primitive['vertices'] = [mu1]
            return primitive
            
    return primitive
```

**Edge Cases and Pitfalls:**
*   The pruning step does not reduce the representation to only point-centered Gaussian ellipses, because the original densification mechanism (cloning and splitting) continues to create new primitives alongside pruning [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The pruning check performs a constant number of distance and correlation calculations per primitive, resulting in $O(1)$ time complexity per primitive [G]. It is triggered exclusively when primitive-level pruning is performed [S1, unofficial].
*   **Memory Complexity:** The mechanism reduces the average storage size required to store vertex coordinates by 24% compared to the variant without pruning [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Reduces scene complexity and storage overhead while refining the Gaussian Splatting representation [S1, unofficial].
*   **Limitations:** Does not eliminate all complex primitives, as densification continuously regenerates triangles and lines [S1, unofficial].
*   **When to use:** Not given in the sources.

## Background
Vertex-level pruning was introduced in the Mixed-Primitive-based Gaussian Splatting (MP-GS) method for surface reconstruction [S1, unofficial]. It was integrated into the MP-GS framework to refine the representation during learning by removing unnecessary vertices where simpler shapes suffice [S1, unofficial].

## Sources
[S1] A Mixed-Primitive-based Gaussian Splatting Method for Surface Reconstruction, https://core.ac.uk/works/308836756, fetched 2026-10-30 (unofficial)
