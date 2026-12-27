# Tetrahedral Mesh Reconstruction for Emission Tomography

Also called: Adaptive Tetrahedral Mesh Reconstruction, Mesh-adaptive Emission Tomography

## Overview
A method for image reconstruction on tetrahedral meshes optimized for emission computed tomography (ECT) with parallel beam geometry, where image intensities are defined at mesh nodes and linearly interpolated inside each tetrahedron [S1]. It differs from standard voxel-based reconstruction by using a deformable mesh that adapts node density to intensity gradients, thereby reducing noise in uniform regions while preserving boundary details [S1]. It builds on [DEFTET](6415-deftet.md) [G].

## How it works
**Inputs:**
*   Tomographic projection data (sinograms) [S1].
*   Initial point cloud defining the domain (typically a finely-spaced uniform cloud) [S1].
*   System parameters: parallel beam geometry, attenuation coefficients, detector geometric response [S1].

**Outputs:**
*   Optimized tetrahedral mesh geometry (node positions and connectivity) [S1].
*   Reconstructed image intensities at mesh nodes [S1].

**Data Structures:**
*   **Mesh:** Defined by a set of nodes $V$ and a set of tetrahedra $T$. Each tetrahedron $t \in T$ is defined by 4 nodes [S1].
*   **Intensity:** Scalar value $I_v$ associated with each node $v \in V$ [S1].
*   **System Matrix:** $A$, where element $A_{ij}$ represents the contribution of node $j$ to projection bin $i$ [S1].

**Method Steps:**

1.  **Initial Reconstruction:**
    Reconstruct a noisy image on the initial finely-spaced uniform point cloud to obtain an initial intensity estimate [S1].

2.  **Mesh Optimization (Two-Stage Process):**
    Adaptively transform the mesh geometry to optimize it for the specific patient data [S1].
    *   **Node Elimination:** Remove nodes located in regions of constant intensity to reduce computational load and noise [S1].
    *   **Node Merging:** Merge nodes along sharp boundaries to maintain geometric integrity [S1].
    *   **Node Motion:** Move nodes in the direction of the mean local intensity gradient to provide higher node density in the boundary regions [S1].

3.  **System Matrix Calculation:**
    For the optimized mesh geometry, calculate the system matrix $A$ using an exact analytical formula [S1]. The calculation must include attenuation correction and detector geometric response [S1].

4.  **Final Reconstruction:**
    Use the optimized mesh and the calculated system matrix $A$ to perform Maximum Likelihood-Expectation Maximization (ML-EM) reconstruction to solve for the node intensities $I_v$ [S1].

5.  **Dynamic Imaging (Optional):**
    For dynamic PET or SPECT imaging:
    *   Generate a quasi-static sinogram by summing projection data from multiple time frames [S1].
    *   Perform system matrix generation using this quasi-static sinogram [S1].
    *   Use this single system matrix to reconstruct individual time frame projections [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def tetrahedral_mesh_reconstruction(projections, initial_point_cloud, attenuation_map, detector_response):
    # Step 1: Initial Reconstruction on Uniform Cloud [S1]
    # Reconstruct a noisy image on the initial finely-spaced uniform point cloud [S1].
    # Not given in the sources.
    initial_intensities = None

    # Step 2: Mesh Optimization [S1]
    mesh = create_tetrahedral_mesh(initial_point_cloud) # Not given in the sources.
    gradients = compute_mean_local_intensity_gradients(mesh, initial_intensities) # Not given in the sources.

    # Remove nodes in constant intensity regions [S1]
    constant_nodes = identify_constant_intensity_nodes(mesh, initial_intensities) # Not given in the sources.
    mesh = remove_nodes_from_mesh(mesh, constant_nodes) # Not given in the sources.

    # Merge nodes along boundaries [S1]
    boundary_nodes = identify_boundary_nodes(mesh, gradients) # Not given in the sources.
    mesh = merge_boundary_nodes_in_mesh(mesh, boundary_nodes) # Not given in the sources.

    # Move nodes in the direction of the mean local intensity gradient [S1]
    for node in mesh.nodes:
        if node not in constant_nodes and node not in boundary_nodes:
            node.position += gradients[node] * step_size # Not given in the sources.

    # Re-triangulate mesh to maintain valid tetrahedral connectivity [G]
    mesh = retriangulate_mesh(mesh) # Not given in the sources.

    # Step 3: System Matrix Calculation [S1]
    # Calculate system matrix A using an exact analytical formula [S1]
    # Include attenuation correction and detector geometric response [S1]
    system_matrix = calculate_system_matrix(mesh, projections.geometry, attenuation_map, detector_response) # Not given in the sources.

    # Step 4: Final Reconstruction [S1]
    # Use the optimized mesh and system matrix for ML-EM reconstruction of node intensities [S1]
    final_intensities = solve_ml_em(mesh, system_matrix, projections) # Not given in the sources.

    return mesh, final_intensities
```

**Parameters:**
*   **Gradient Threshold:** Determines what constitutes a "boundary" for node movement and merging. Not given in the sources.
*   **Constant Intensity Threshold:** Determines what constitutes a "constant intensity region" for node removal. Not given in the sources.
*   **Learning Rate:** Step size for node movement along the gradient. Not given in the sources.
*   **ML-EM Iterations:** Number of iterations for the reconstruction algorithm. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Boundary Preservation:** Node merging must preserve sharp boundaries to avoid blurring [S1].
*   **Quasi-static Assumption:** In dynamic imaging, the assumption that the sum of projections represents a valid static geometry may introduce errors if there is significant motion between frames. Not given in the sources.

## Operating characteristics
*   **Time Complexity:** The method involves iterative reconstruction (ML-EM) and mesh optimization. Not given in the sources.
*   **Memory Complexity:** Proportional to the number of mesh nodes and tetrahedra. The system matrix is sparse. Not given in the sources.
*   **Performance:** Evaluated on simulated projections of the NCAT phantom, dynamic SPECT phantom, patient studies, and dynamic microPET rat studies [S1]. Compared to standard voxel-based reconstruction for high and low signal-to-noise ratio datasets [S1]. Results demonstrate that tetrahedral mesh-based images represent the data effectively [S1].
*   **Strengths:** Intrinsically three-dimensional, multi-level resolution property, reduced noise in uniform regions, preserved boundary details [S1].
*   **Limitations:** Requires complex mesh optimization. System matrix calculation is computationally intensive. Not given in the sources.

## Background
*   **Origin:** The method was presented in a paper by [S1].
*   **History:** It is a practical implementation of image reconstruction on tetrahedral meshes optimized for emission computed tomography [S1]. It builds on the concept of deformable meshes (DEFTET) but applies it specifically to ECT with parallel beam geometry [G].
*   **Applications:** PET and SPECT imaging, including dynamic studies [S1].

## Sources
[S1] Practical implementation of tetrahedral mesh reconstruction in emission tomography, https://iopscience.iop.org/article/10.1088/0031-9155/58/9/3001/meta, fetched 2026-10-31
