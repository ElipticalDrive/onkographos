# Level-Set Remeshing
Also called: implicit function meshing, isosurface extraction via level-set

## Overview
Level-set remeshing extracts an isosurface (typically the zero level-set) from a scalar field defined on a background mesh by remeshing the domain to conform to the interface [S1, unofficial]. It is used for extracting surfaces from signed distance functions, generating meshes from implicit functions, multi-material interface meshing, and shape optimization [S1, unofficial]. Unlike standard grid-based traversal methods that rely on implicit connectivity, this method operates on unstructured meshes where the scalar field is explicitly evaluated at vertices, allowing for complex implicit shapes and boolean operations [S1, unofficial]. It builds on [Unstructured and Arbitrary Grid Methods](11103-unstructured-and-arbitrary-grid-methods.md) [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A background mesh (unstructured grid) and a scalar field array (level-set values) evaluated at each vertex [S1, unofficial].
*   **Output:** A remeshed unstructured grid where the zero-isosurface of the scalar field is explicitly represented by mesh faces/edges [S1, unofficial]. The output may contain both volume cells (tetrahedra/hexahedra) and boundary surface cells (triangles/quads) depending on the mode [S1, unofficial].

**Data Structures:**
*   **Background Mesh:** Contains vertices, cells, and boundary references. For boundary-only splitting, explicit referenced boundary entities (e.g., edges in 3D, faces in 2D) must be present [S1, unofficial].
*   **Level-Set Array:** A 1D or 2D array of shape $(N, 1)$ or $(N,)$ where $N$ is the number of vertices. Each entry $\phi_i$ corresponds to the scalar value at vertex $v_i$ [S1, unofficial].

**Formulas:**
The level-set function $\phi(v)$ is evaluated at each vertex $v$ [S1, unofficial]. Common implicit functions include:
*   **Sphere:** $\phi(v) = \|v - c\| - r$, where $c$ is the center and $r$ is the radius [S1, unofficial].
*   **Torus:** $\phi(v) = \sqrt{q^2 + z^2} - r$, where $q = \sqrt{(x-x_c)^2 + (y-y_c)^2} - R$, and $(x_c, y_c, z_c)$ is the torus center [S1, unofficial].
*   **Gyroid:** $\phi(v) = \sin(x)\cos(y) + \sin(y)\cos(z) + \sin(z)\cos(x)$, scaled by a factor [S1, unofficial].
*   **Boolean Union:** $\phi_{union} = \min(\phi_1, \phi_2)$ [S1, unofficial].
*   **Boolean Intersection:** $\phi_{intersection} = \max(\phi_1, \phi_2)$ [S1, unofficial].
*   **Boolean Subtraction:** $\phi_{sub} = \max(\phi_1, -\phi_2)$ [S1, unofficial].

**Parameters:**
*   `hausd`: Hausdorff distance tolerance for the approximation of the level-set. Typical value: 0.0001 [S1, unofficial].
*   `surface_only`: Boolean flag. If `True`, discretizes the level set only on the mesh boundary, leaving interior regions unsplit. Default is `False` [S1, unofficial].
*   `hmin`, `hmax`: Minimum and maximum edge lengths for the remeshing process [S1, unofficial].

**Steps:**
1.  **Define Background Mesh:** Load or generate a background mesh that encompasses the region where the level-set is defined [S1, unofficial].
2.  **Evaluate Level-Set:** Compute the scalar field values for each vertex in the background mesh using the chosen implicit function [S1, unofficial].
3.  **Call Remeshing Function:** Invoke the remeshing engine passing the background mesh and the computed level-set array [S1, unofficial].
4.  **Handle Output:** Extract the resulting mesh. If `surface_only=True`, the output may contain only boundary patches; otherwise, it contains the full remeshed domain [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def sphere_levelset(coords, center=(0.5, 0.5, 0.5), radius=0.3):
    """Compute signed distance to a sphere for a set of coordinates."""
    return (np.linalg.norm(coords - np.array(center), axis=1) - radius).reshape(-1, 1)

def remesh_levelset(mesh, levelset, surface_only=False, hausd=0.0001):
    """
    Extract isosurface from a level-set on a background mesh.
    
    Args:
        mesh: Background mesh object with .points attribute.
        levelset: Array of shape (N, 1) with level-set values per vertex.
        surface_only: If True, only split boundary faces.
        hausd: Hausdorff tolerance.
        
    Returns:
        Remeshed mesh object.
    """
    # Compute level-set values if not provided
    if levelset is None:
        levelset = sphere_levelset(mesh.points)
        
    # Call the underlying remeshing engine
    # The engine expects the mesh and the level-set array
    discretized = mesh.mmg.remesh_levelset(
        levelset,
        surface_only=surface_only,
        hausd=hausd
    )
    
    return discretized
```

**Edge Cases and Pitfalls:**
*   **Boundary References:** MMG requires relevant boundary entities and references to be present where the engine uses them. For example, an MMGS mesh needs explicit referenced boundary edges [S1, unofficial].
*   **Surface Only Mode:** When `surface_only=True`, the method corresponds to MMG's `-lssurf` mode. It splits boundary faces without creating an interior material interface. In 3D, it splits boundary faces; in 2D and on surface meshes, it splits applicable boundary or referenced edges [S1, unofficial].
*   **Output Structure:** For MMG3D, the returned UnstructuredGrid contains both tetrahedra and referenced boundary triangles. Selecting a boundary patch requires filtering by cell type and reference ID [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Handles complex implicit shapes and boolean operations easily. Works on unstructured meshes [S1, unofficial].
*   **Limitations:** Requires a background mesh. Boundary conditions must be correctly specified for boundary-only splitting [S1, unofficial].
*   **When to Use:** When extracting isosurfaces from implicit functions defined on unstructured domains or when multi-material interface meshing is required [S1, unofficial].
*   **When Not to Use:** When the domain is a regular grid and standard methods (e.g., Marching Cubes) are sufficient [G].

## Background
Level-set remeshing is implemented in the MMG library, a mesh adaptation library. The method is exposed via Python bindings (mmgpy) [S1, unofficial]. The `surface_only` parameter corresponds to MMG's `-lssurf` mode [S1, unofficial].

## Sources
[S1] Level-Set Extraction - mmgpy, https://kmarchais.github.io/mmgpy/latest/tutorials/levelset-extraction/, fetched 2026-11-05 (unofficial)
