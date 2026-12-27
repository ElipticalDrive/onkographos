# Local Optimization with Regularization and Silhouette Fitting
Also called: Local adjustment, Mesh regularization and fitting

## Overview
This method refines a tetrahedral mesh by applying local vertex displacements to improve mesh quality and fit the surface to volumetric input data [S1, unofficial]. It addresses the loss of non-rigid details (e.g., cloth folds) and mesh degradation caused by large global deformations [S1, unofficial]. Unlike its sibling [TetWeave Late-Stage Optimization](2583-tetweave-late-stage-optimization.md) which focuses on late-stage cleanup, this method integrates regularization and silhouette fitting forces simultaneously during the refinement phase [S1, unofficial].

## How it works
**Inputs:**
*   Current mesh vertex positions $P = \{p_i\}$ [S1, unofficial].
*   One-ring neighborhood $N(i)$ for each vertex $p_i$ [S1, unofficial].
*   Euclidean Distance Transform (EDT) of the volumetric input data [S1, unofficial].
*   Normal vector $\tilde{n}_{p_i}$ at each vertex $p_i$ [S1, unofficial].
*   Force weights for regularization and silhouette fitting [S1, unofficial].

**Outputs:**
*   Updated vertex positions $P'$ [S1, unofficial].

**Data Structures:**
*   Vertex position: 3D vector $(x, y, z)$ [G].
*   Vertex velocity: 3D vector $(v_x, v_y, v_z)$, initialized to zero [S1, unofficial].
*   Edge length: Scalar distance between connected vertices [G].

**Steps:**
1.  **Initialize:** Set velocity $v_i = 0$ for all vertices $p_i$ and assume unit mass for all vertices [S1, unofficial].
2.  **Iterate:** For $t = 1$ to $250$:
    a.  Compute regularization force $f_r(p_i)$ for each vertex [S1, unofficial].
    b.  Compute silhouette fitting force $f_s(p_i)$ for each vertex [S1, unofficial].
    c.  Compute total force $F_i = w_r f_r(p_i) + w_s f_s(p_i)$, where $w_r$ and $w_s$ are weights [S1, unofficial].
    d.  Update velocity and position using a simple explicit Runge-Kutta integrator [S1, unofficial].
3.  **Return:** Updated vertex positions $P'$ [S1, unofficial].

**Formulas:**
*   **Regularization Force:**
    $$f_r(p_i) = \sum_{j \in N(i)} (||p_i - p_j|| - \bar{r}_i) \frac{p_i - p_j}{||p_i - p_j||}$$
    Where:
    *   $N(i)$ is the set of vertices in the one-ring neighborhood of $p_i$ [S1, unofficial].
    *   $\bar{r}_i$ is the current average length of edges adjacent to $p_i$: $\bar{r}_i = \frac{1}{|N(i)|} \sum_{j \in N(i)} ||p_i - p_j||$ [S1, unofficial].
    *   The term $(||p_i - p_j|| - \bar{r}_i)$ acts as a spring displacement favoring equi-length edges [S1, unofficial].
    *   The term $\frac{p_i - p_j}{||p_i - p_j||}$ is the unit direction vector [S1, unofficial].
    *   Only the **tangential component** of the resulting vector is used [S1, unofficial].
*   **Silhouette Fitting Force:**
    $$f_s(p_i) = \text{EDT}(p_i) \tilde{n}_{p_i}$$
    Where:
    *   $\tilde{n}_{p_i}$ is the normal vector at $p_i$ [S1, unofficial].
    *   $\text{EDT}(p_i)$ is the Euclidean Distance Transform value at $p_i$ [S1, unofficial].
    *   This force pushes the vertex toward the visual hull surface [S1, unofficial].
*   **Integration:**
    *   Time steps: $250$ [S1, unofficial].
    *   Mass: Unit mass for all vertices [S1, unofficial].
    *   Integrator: Simple explicit Runge-Kutta integrator to ensure trivial parallelizability [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def local_optimization(vertices, adjacency, edt_func, normals, w_r, w_s, dt=1.0):
    # vertices: list of 3D positions
    # adjacency: list of lists, adjacency[i] contains indices of N(i)
    # edt_func: callable returning EDT value at a 3D point
    # normals: list of 3D normal vectors
    # w_r, w_s: regularization and silhouette fitting weights
    # dt: integration timestep
    velocities = [vec3(0, 0, 0) for _ in vertices]
    for step in range(250):
        forces = []
        for i, p_i in enumerate(vertices):
            # Regularization force
            reg_force = vec3(0, 0, 0)
            neighbors = adjacency[i]
            r_bar_i = sum(norm(vertices[j] - p_i) for j in neighbors) / len(neighbors)
            for j in neighbors:
                p_j = vertices[j]
                diff = p_i - p_j
                length = norm(diff)
                spring_vec = (length - r_bar_i) * (diff / length)
                reg_force += spring_vec
            # Tangential projection
            n_i = normals[i]
            reg_force = reg_force - dot(reg_force, n_i) * n_i
            # Silhouette fitting force
            fit_force = edt_func(p_i) * n_i
            # Total force (unit mass)
            total_force = w_r * reg_force + w_s * fit_force
            forces.append(total_force)
        # Simple explicit Runge-Kutta integrator (source specifies "simple Runge-Kutta explicit integrator")
        for i in range(len(vertices)):
            velocities[i] += forces[i] * dt
            vertices[i] += velocities[i] * dt
    return vertices
```

**Parameters:**
*   Integration steps: $250$ [S1, unofficial].
*   Force weights ($w_r, w_s$): Adjustable to balance regularization and shape fitting based on noise in the volume sequence [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Mesh Quality Degradation:** Large deformations in the global step can degrade mesh quality, necessitating this regularization step [S1, unofficial].
*   **Non-Rigid Details:** Global ARAP deformation misses non-rigid details like cloth folds or hair; silhouette fitting recovers these [S1, unofficial].
*   **Tangential Projection:** If the normal $\tilde{n}_{p_i}$ is inaccurate, the tangential projection may be incorrect, leading to undesirable normal displacement [G].

## Operating characteristics
*   **Time Complexity:** $O(V \cdot T)$, where $V$ is the number of vertices and $T=250$ is the number of integration steps [S1, unofficial]. Each step involves neighborhood summation, which is $O(1)$ on average for tetrahedral meshes [G].
*   **Memory Complexity:** $O(V)$ for storing positions, velocities, and forces [G].
*   **Performance:** Tested on datasets with ~19,234 vertices (cheerleader) and ~8,048 vertices (astronaut) at ~180 × 270 × 170 voxel resolution [S1, unofficial].
*   **Scaling:** The method scales linearly with vertex count and is trivially parallelizable due to independent vertex updates [S1, unofficial].
*   **Strengths:** Recovers non-rigid details; improves mesh quality; parallelizable [S1, unofficial].
*   **Limitations:** Requires accurate normals and EDT; sensitive to force weights [S1, unofficial].
*   **When to use:** Late-stage refinement after global deformation when mesh quality has degraded or non-rigid details are missing [S1, unofficial].
*   **When not to use:** When the input volume is too noisy to provide reliable EDT values or when real-time performance constraints prohibit the 250-step integration [S1, unofficial][G].

## Background
This method is part of the "4D Mesh Reconstruction from Time-Varying Voxelized Geometry through ARAP Tracking" pipeline [S1, unofficial]. It was developed to handle non-rigid deformations in volumetric visual hull reconstruction data, such as from a 24-camera rig [S1, unofficial]. The approach builds on ARAP global deformation by adding a local optimization phase to correct detail loss and mesh topology degradation [S1, unofficial].

## Sources
[S1] 4D Mesh Reconstruction from Time-Varying Voxelized Geometry through ARAP Tracking, https://doi.org/10.2312/egsh.20151002, fetched 2026-10-26 (unofficial)
