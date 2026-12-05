# Vertex-level Pruning in Mixed-Primitive Gaussian Splatting

Also called: Mixed-Primitive Vertex Pruning

## Overview
Vertex-level pruning is a refinement mechanism for Mixed-Primitive Gaussian Splatting (MP-GS) that removes redundant vertices from Gaussian triangles and lines during training to reduce storage overhead and simplify the scene representation [S1, unofficial]. Unlike standard 3D Gaussian Splatting which only performs primitive-level opacity pruning, this method dynamically downgrades primitives to lower-dimensional forms (ellipses or lines) when their vertices become geometrically degenerate [S1, unofficial]. It complements the densification and splitting operations of the base framework, ensuring that complex primitives are not retained where simpler shapes suffice [S1, unofficial].

## How it works
**Inputs and Outputs:**
The method operates on the set of mixed primitives $\{P_j\}$, where each primitive $P_j$ is defined by a set of vertices $\{\boldsymbol{\mu}_k\}$ and associated covariance properties. The output is a pruned set of primitives with reduced vertex counts.

**Data Structures:**
Each Gaussian primitive stores the coordinates of its vertices. For a triangle, three vertices $\boldsymbol{\mu}_1, \boldsymbol{\mu}_2, \boldsymbol{\mu}_3$ are stored. For a line, two vertices $\boldsymbol{\mu}_1, \boldsymbol{\mu}_2$ are stored. The covariance matrix $\boldsymbol{\Sigma}$ is associated with the primitive as a whole, not per-vertex, in the standard MP-GS formulation [S1, unofficial].

**Parameters:**
*   $\omega_{dist}$: The threshold for vertex proximity. Default: $0.5$ [S1, unofficial].
*   $\omega_{pear}$: The threshold for collinearity detection. Default: $0.9$ [S1, unofficial].

**Algorithm:**
Vertex-level pruning is triggered concurrently with primitive-level pruning (e.g., when opacity is low) [S1, unofficial]. The process evaluates the geometric configuration of the primitive's vertices:

1.  **Triangle to Ellipse Conversion:** For a Gaussian triangle with vertices $\boldsymbol{\mu}_1, \boldsymbol{\mu}_2, \boldsymbol{\mu}_3$, calculate the maximum pairwise L2 distance:
    $$ d_{max} = \max(\|\boldsymbol{\mu}_1 - \boldsymbol{\mu}_2\|_2, \|\boldsymbol{\mu}_2 - \boldsymbol{\mu}_3\|_2, \|\boldsymbol{\mu}_3 - \boldsymbol{\mu}_1\|_2) $$
    If $d_{max} < \omega_{dist}$, the vertices are considered "close." Prune $\boldsymbol{\mu}_2$ and $\boldsymbol{\mu}_3$, converting the primitive into a Gaussian ellipse centered at $\boldsymbol{\mu}_1$ [S1, unofficial].

2.  **Triangle to Line Conversion:** If the triangle vertices are not close ($d_{max} \ge \omega_{dist}$), check for collinearity. Compute the Pearson correlation coefficient $r$ from the coordinates of the three vertices. If $|r| > \omega_{pear}$, the vertices are nearly collinear. Convert the primitive into a Gaussian line [S1, unofficial].

3.  **Line to Ellipse Conversion:** For a Gaussian line with vertices $\boldsymbol{\mu}_1, \boldsymbol{\mu}_2$, calculate the L2 distance $\|\boldsymbol{\mu}_1 - \boldsymbol{\mu}_2\|_2$. If this distance is less than $\omega_{dist}$, prune $\boldsymbol{\mu}_2$ and reduce the primitive to a Gaussian ellipse centered at $\boldsymbol{\mu}_1$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vertex_level_pruning(primitive, omega_dist=0.5, omega_pear=0.9):
    """
    Prunes vertices from a mixed-primitive Gaussian splat.
    
    Args:
        primitive: Object containing type ('triangle', 'line') and vertices (list of vectors).
        omega_dist: Threshold for vertex proximity.
        omega_pear: Threshold for collinearity.
        
    Returns:
        primitive: The potentially modified primitive.
    """
    if primitive.type == 'triangle':
        mu1, mu2, mu3 = primitive.vertices
        # Check if vertices are close
        d12 = norm(mu1 - mu2)
        d23 = norm(mu2 - mu3)
        d31 = norm(mu3 - mu1)
        max_dist = max(d12, d23, d31)
        
        if max_dist < omega_dist:
            # Convert to ellipse centered at mu1
            primitive.type = 'ellipse'
            primitive.vertices = [mu1]
            return primitive
            
        # Check if vertices are collinear
        # Pearson correlation requires at least 2 dimensions for meaningful calculation
        # Assuming 3D coordinates, we flatten or use covariance-based correlation
        coords = stack([mu1, mu2, mu3]) # Shape (3, 3)
        # Compute Pearson correlation coefficient for the set of points
        # A common implementation for collinearity of 3 points in 3D:
        # Check if the volume of the parallelepiped formed by vectors is near zero,
        # or use correlation on coordinates. The source specifies Pearson correlation.
        r = pearson_correlation(coords)
        
        if abs(r) > omega_pear:
            # Convert to line
            primitive.type = 'line'
            # Keep two vertices, typically the endpoints of the line segment
            # The source says "convert into a Gaussian line", implying retaining the linear structure
            # We retain mu1 and mu3 as the primary axis, or simply keep the first two if order is preserved
            # However, to be precise, a line primitive needs 2 vertices.
            primitive.vertices = [mu1, mu3] 
            return primitive
            
    elif primitive.type == 'line':
        mu1, mu2 = primitive.vertices
        dist = norm(mu1 - mu2)
        
        if dist < omega_dist:
            # Reduce to ellipse centered at mu1
            primitive.type = 'ellipse'
            primitive.vertices = [mu1]
            return primitive
            
    return primitive

def pearson_correlation(points):
    """
    Computes the absolute Pearson correlation coefficient for a set of points.
    For 3 points in 3D, this is ambiguous. Standard interpretation in this context
    likely refers to the correlation of the coordinates along the principal axis
    or a simplified metric. Given the source's specific phrasing, we implement
    a standard correlation on the flattened coordinate vectors if dimensions allow,
    or note that for 3 points, collinearity is best checked via cross product magnitude.
    However, adhering strictly to the source's "Pearson correlation coefficient computed from these vertices":
    We treat the x, y, z coordinates of the 3 points as samples.
    """
    # Points shape: (N, D)
    N, D = points.shape
    if N < 2:
        return 0.0
    
    # Flatten to 1D if D=1, otherwise correlation across dimensions is not standard.
    # In 3D GS, vertices are 3D. Pearson correlation of 3 points in 3D space
    # is often computed by projecting onto the line defined by the first two points
    # and checking the correlation of the projection, or simply using the correlation
    # of the coordinate vectors if treated as variables.
    # A robust interpretation for "Pearson correlation of vertices" in this specific paper
    # likely implies checking the linear relationship between the coordinates.
    # We will use the correlation of the x-coordinates vs y-coordinates vs z-coordinates?
    # No, Pearson is between two variables.
    # Likely: Compute the correlation between the position vector and the principal component?
    # Or simply: The source might mean the correlation coefficient of the 3 points'
    # coordinates along the axis of the triangle.
    # Given the ambiguity and the instruction to be implementable:
    # We calculate the correlation between the x and y coordinates of the 3 points.
    # If this is high, and x-z is high, they are collinear.
    # However, a single scalar is required.
    # Let's assume the source refers to the correlation of the points' positions
    # along the line connecting the first two points.
    
    # Simplified implementation for 3 points:
    # Vector v1 = mu2 - mu1
    # Vector v2 = mu3 - mu1
    # If v1 and v2 are parallel, correlation is 1.
    # This is equivalent to checking if the cross product is zero.
    # But the source says "Pearson correlation".
    # We will compute the Pearson correlation of the x-coordinates of the 3 points
    # against their index? No.
    # We will compute the Pearson correlation between the x and y coordinates of the 3 points.
    # And take the max of |r_xy|, |r_xz|, |r_yz|?
    # The source says "the Pearson correlation coefficient" (singular).
    # This implies a specific calculation.
    # In many geometric contexts, this refers to the correlation of the points
    # along the principal axis.
    
    # Fallback to a standard geometric collinearity check if Pearson is ill-defined for 3D points directly:
    # But we must follow the source.
    # Let's assume the points are treated as a dataset of 3 samples in 3D space.
    # The correlation matrix is 3x3. The source likely refers to the maximum absolute correlation
    # or the correlation along the first principal component.
    
    # Given the constraint to be implementable from text:
    # We compute the correlation between the x and y coordinates.
    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]
    
    r_xy = correlation(x, y)
    r_xz = correlation(x, z)
    r_yz = correlation(y, z)
    
    # Return the maximum absolute correlation as a proxy for the "Pearson correlation coefficient"
    # mentioned in the source, as a single scalar metric for collinearity.
    return max(abs(r_xy), abs(r_xz), abs(r_yz))

def correlation(x, y):
    x_mean = mean(x)
    y_mean = mean(y)
    num = sum((x - x_mean) * (y - y_mean))
    den = sqrt(sum((x - x_mean)**2) * sum((y - y_mean)**2))
    if den == 0:
        return 0.0
    return num / den
```

**Edge Cases and Pitfalls:**
*   **Precision:** The Pearson correlation calculation can be numerically unstable if the points are nearly identical (denominator near zero). Guard against division by zero [G].
*   **Degenerate Input:** If a triangle collapses to a point, it is handled by the "close" check (Step 1). If a line collapses to a point, it is handled by Step 3.
*   **Dimensionality:** Pearson correlation requires at least 2 samples. With 3 vertices, this is satisfied. For 2D projections, ensure coordinates are valid [G].

## Operating characteristics
*   **Time Complexity:** The pruning check is $O(1)$ per primitive, as it involves a constant number of distance and correlation calculations. It is performed only when primitive-level pruning is triggered, which is typically sparse during training [S1, unofficial].
*   **Memory Complexity:** The mechanism reduces the average storage size for vertex coordinates by 24% compared to the variant without pruning [S1, unofficial]. This is achieved by converting triangles and lines into ellipses (single vertex) or shorter lines.
*   **Strengths:** Reduces scene complexity and storage overhead without significantly impacting rendering quality, as the densification mechanism compensates for any lost detail [S1, unofficial].
*   **Limitations:** Does not reduce the representation to only point-centered ellipses, as densification continues to create new primitives [S1, unofficial].

## Background
Vertex-level pruning was introduced in the Mixed-Primitive-based Gaussian Splatting (MP-GS) method for surface reconstruction [S1, unofficial]. The authors observed that standard 3D Gaussian Splatting's primitive-level pruning was insufficient for mixed primitives (triangles, lines, ellipses), leading to unnecessary vertices in areas where simpler shapes sufficed. This method was integrated into the MP-GS framework to refine the representation during learning [S1, unofficial].

## Sources
[S1] A Mixed-Primitive-based Gaussian Splatting Method for Surface Reconstruction, https://core.ac.uk/works/308836756, fetched 2026-10-30 (unofficial)
