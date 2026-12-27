# Adjustable Center Point for Voronoi Partitioning


## Overview
This method modifies Voronoi partitioning within a simplex by shifting the central "Y-point" to an arbitrary location within the simplex [S1]. It solves the problem of inaccurate material interface reconstruction when the standard assumption of equal material distribution fails, such as at T-intersections where one material occupies half the volume and the others one-quarter each [S1]. Unlike standard Voronoi decomposition that assumes symmetric sectors, this approach adapts the partitioning geometry to local material fractions observed in a neighborhood [S1].

## How it works
**Inputs and Outputs:**
- Input: A simplex (triangle for three materials, tetrahedron for four materials) with associated material fractions or vertex data [S1].
- Input: A sampling neighborhood around the simplex to determine local material distribution [S1].
- Output: Adjusted center point coordinates $c$ within the simplex and adjusted edge intersection parameters [S1].

**Data Structures:**
- For a three-material case, the simplex is a triangle [S1].
- For a four-material case, the simplex is a tetrahedron [S1].
- The center point $c$ is defined by barycentric coordinates $(\lambda_1, \lambda_2, \lambda_3)$ for triangles or $(\lambda_1, \lambda_2, \lambda_3, \lambda_4)$ for tetrahedra [S1].

**Steps:**
1. **Sample Neighborhood:** Determine the local material distribution by sampling a larger neighborhood surrounding the specific cell to understand how to weigh the materials about the "Y point" [S1].
2. **Determine Adjustment:** Calculate the new position for the center point $c$ based on the sampled material weights, shifting it away from the geometric centroid to reflect asymmetries like T-intersections [S1].
3. **Adjust Edges:** Modify the edges that determine intersections between material sectors so they radiate appropriately from the new center point $c$ [S1].
4. **Handle Higher Dimensions:** In an $m$-material case, adjusting the center of the $m$-simplex requires corresponding adjustments to the "center" vertices on the faces of the simplex to ensure separating surfaces remain planar [S1].

**Formulas:**
- Standard three-material center: $c = (1/3, 1/3, 1/3)$ [S1].
- Adjusted center: $c = (\lambda_1, \lambda_2, \lambda_3)$ for triangles or $c = (\lambda_1, \lambda_2, \lambda_3, \lambda_4)$ for tetrahedra, where $\lambda_i$ are derived from neighborhood sampling [S1].

**Parameters:**
- Neighborhood sampling radius and material weighting scheme: Not given in the sources [S1].

**Pitfalls:**
- In the four-material case, simply moving the center of the tetrahedron is insufficient; the "center" vertices on the faces must also be adjusted to maintain planar separating surfaces [S1].
- The method assumes that sampling a larger neighborhood provides a representative weight for the local "Y point" adjustment [S1].

## Subtopics

### [Variational Tetrahedral Mesh Generation from Discrete Volume Data](20375-variational-tetrahedral-mesh-generation-from-discrete-volume.md)
This method generates high-quality tetrahedral meshes directly from discrete volumetric data (voxels) without requiring an intermediate polygonal surface mesh. It solves the problem of poor mesh quality and discretization error inherent in voxel-based meshing by using a variational clustering framework to aggregate voxels into cells, replacing each with a vertex, and then triangulating these vertices. Unlike surface-based meshing methods that enrich an input surface with new vertices—often inducing bad aspect ratios at boundaries—this method constrains sites near object boundaries to preserve accuracy and quality.

### Centroid Approximation
An acceleration technique for computing Voronoi cell centroids by averaging the positions of projected and un-projected vertices associated with the cell, instead of evaluating the exact centroid [S2]. It solves the problem of high computational cost associated with exact centroid calculation [S2]. In practice, this approximation yields no noticeable difference in final results [S2].

## Operating characteristics
Not given in the sources.

## Background
The method is described as a direct generalization of Nielson's and Franke's algorithm [S1]. It addresses limitations in isosurface-type algorithms where material boundaries in tetrahedra cannot be detected if the isosurface enters a tetrahedron but only intersects one edge, relying solely on vertex information [S1].

## Sources
[S1] Constructing Material Interfaces from Data Sets with Volume-Fraction Information, https://digital.library.unt.edu/ark:/67531/metadc739076/?q=marching cubes, fetched 2026-10-28
[S2] DCCVT: Differentiable Clipped Centroidal Voronoi Tessellation, https://arxiv.org/abs/2601.13603v1, fetched 2026-10-26
