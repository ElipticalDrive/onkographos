# DEFTET

Also called: D EF T ET, Deformable Tetrahedral Mesh, Novel View Synthesis and Multi-view 3D Reconstruction with DEFTET, Single Image 3D Reconstruction with DEFTET

## Overview
DEFTET (Deformable Tetrahedral Mesh) is a volumetric 3D shape representation that utilizes a tetrahedral mesh for reconstruction, optimizing for both vertex placement (deformation) and binary occupancy of each tetrahedron [S1, S2, unofficial]. It represents arbitrary topology and produces high-fidelity reconstructions with a lower memory footprint than voxels [S1, S2, unofficial]. Unlike voxel grids which suffer from aliasing (staircase pattern) and require high resolution for fidelity, DEFTET deforms vertices to align with surfaces, bypassing aliasing and achieving high fidelity at lower memory [S2, unofficial]. Unlike Differentiable Marching Cubes (DMC) which constrains vertices to regular grid edges, DEFTET learns to deform 3D vertices freely, providing more flexibility and avoiding corner cases on available topologies [S1, S2, unofficial]. It outputs an explicit tetrahedral mesh representation, unlike implicit methods, allowing direct use in downstream tasks like physics-based simulation or artist editing [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Observations $I$ (image, point cloud, or multi-view images).
*   **Output:** A set of deformed vertices $V'$, tetrahedron occupancies $O$, and per-vertex attributes (color $C$, visibility $D$).

**Data Structures:**
The representation is defined on a spatial graph operating in a unit cube bounding box.
*   **Vertices:** $v_i = [x_i, y_i, z_i]^T$ for $i \in \{1, \dots, N\}$.
*   **Faces:** $f_s = [v_{as}, v_{bs}, v_{cs}]$ for $s \in \{1, \dots, F\}$, where each face is defined by three vertex indices.
*   **Tetrahedra:** $T_k = [v_{ak}, v_{bk}, v_{ck}, v_{dk}]$ for $k \in \{1, \dots, K\}$, where each tetrahedron is defined by four vertex indices.
*   **Occupancy:** $O_k \in [0, 1]$ for each tetrahedron $T_k$. Occupancy depends on vertex positions: $O_k = O_k(e(T_k))$ [S1, S2, unofficial].

**Initialization:**
1.  Initialize a fixed tetrahedral mesh by fully tetrahedralizing a unit cube bounding box using QuarTet [S1, S2, unofficial].
2.  The number of vertices and their adjacency are fixed and proportional to the network's output size [S1, unofficial].

**Neural Network Prediction:**
A neural network $h$ predicts relative offsets and occupancies:
$$ \{ \Delta x_i, \Delta y_i, \Delta z_i \}_{i=1}^N, \{ O_k \}_{k=1}^K = h(v, I; \theta) $$
where $\theta$ parameterizes the network [S1, S2, unofficial].

**Inference Steps:**
1.  **Deform Vertices:** Compute deformed vertex positions:
    $$ v'_i = [x_i + \Delta x_i, y_i + \Delta y_i, z_i + \Delta z_i]^T $$
2.  **Threshold Occupancy:** Threshold tetrahedra with $O_k > \text{threshold}$ (threshold optimized on validation set) [S1, S2, unofficial].
3.  **Extract Surface:** Define the object surface as the set of triangular faces shared by two neighboring tetrahedra with different occupancy labels. Discard internal faces shared by two occupied tetrahedra to obtain the surface mesh [S1, S2, unofficial].

**Differentiable Rendering:**
To enable gradient propagation from 2D images to 3D mesh parameters:
1.  Assign each vertex $v_i$ RGB color $C_i$ and visibility $D_i$ [S2, unofficial].
2.  For pixel $I_j$, shoot a ray from the camera origin through the pixel.
3.  Find hit faces $\{f_{l1}, \dots, f_{lL}\}$ sorted by depth [S1, S2, unofficial].
4.  For each face $f_{lk} = (v_a, v_b, v_c)$, compute barycentric weights:
    $$ \{w_a, w_b, w_c\} = \text{Barycentric}(v_a, v_b, v_c, I_j) $$
5.  Interpolate attributes:
    $$ D_j^k = w_a D_a + w_b D_b + w_c D_c $$
    $$ C_j^k = w_a C_a + w_b C_b + w_c C_c $$
6.  Compute face visibility $m_k$ in pixel $I_j$:
    $$ m_k = \prod_{i=1}^{k-1} (1 - D_j^i) D_j^k $$
    This ensures a face is visible only if all preceding faces are not visible [S1, S2, unofficial].
7.  Compute pixel color $R_j$ and visibility $M_j$:
    $$ M_j = \sum_{k=1}^L m_k $$
    $$ R_j = \sum_{k=1}^L m_k C_j^k $$

**Loss Functions:**
The total loss is a weighted sum of reconstruction and regularization terms:
$$ L_{\text{all}}(\theta) = \lambda_{\text{recon}} L_{\text{recon}} + \lambda_{\text{vol}} L_{\text{vol}} + \lambda_{\text{lap}} L_{\text{lap}} + \lambda_{\text{sm}} L_{\text{sm}} + \lambda_{\text{del}} L_{\text{del}} + \lambda_{\text{amips}} L_{\text{amips}} $$
where $\lambda$ terms are hyperparameters [S1, S2, unofficial].

*   **3D Reconstruction Loss (with Ground Truth):**
    *   **Occupancy Loss:** Binary Cross Entropy on occupancy $O_k$ vs ground truth $\hat{O}_k$:
        $$ L_{\text{occ}}(\theta) = \sum_{k=1}^K \hat{O}_k \log(O_k) + (1 - \hat{O}_k) \log(1 - O_k) $$
        Ground truth $\hat{O}_k$ is obtained by calculating the winding number of the tetrahedron centroid w.r.t. the ground truth boundary mesh. If winding number > 0, $\hat{O}_k = 1$, else 0 [S1, S2, unofficial].
    *   **Surface Loss:**
        $$ L_{\text{surf}}(\theta) = \sum_{p \in \mathcal{S}} \min_{f \in \mathcal{F}} \text{dist}_f(p, f) + \sum_{q \in \mathcal{S}_{\mathcal{F}}} \min_{p \in \mathcal{S}} \text{dist}_p(p, q) $$
        where $\mathcal{S}$ are points sampled from target surface, $\mathcal{F}$ are faces with $P_s(\mathbf{v})=1$, $\text{dist}_f$ is L2 distance from point to face, $\text{dist}_p$ is L2 distance from point to point [S1, S2, unofficial].
    *   **Total 3D Loss:**
        $$ L_{\text{recon3D}}(\theta) = L_{\text{occ}} + \lambda_{\text{surf}} L_{\text{surf}} $$

*   **2D Reconstruction Loss (Image Supervision):**
    $$ L_{\text{recon2D}} = \sum_j |R_j^{GT} - R_j|_1 + \lambda_{\text{mask}} |M_j^{GT} - M_j|_1 $$
    where $R_j$ is rendered color, $M_j$ is rendered visibility, and GT denotes ground truth [S1, S2, unofficial]. Note: The source text contains a typo in Eq 12 showing $|R_j^{GT} - R_j|_1$ twice, but context implies the second term is on masks/visibility [S2, unofficial].

*   **Regularization Terms:**
    *   $L_{\text{lap}}$: Penalizes change in relative positions of neighboring vertices.
    *   $L_{\text{del}}$: Penalizes large deformation per vertex.
    *   $L_{\text{vol}}$: Penalizes volume differences per tetrahedron.
    *   $L_{\text{amips}}$: Penalizes tetrahedron distortion.
    *   $L_{\text{sm}}$: Penalizes normal differences between neighboring faces (when 3D GT available) [S1, S2, unofficial].

**2D Occupancy Prediction Variant:**
For 2D supervision, predict per-vertex occupancy $D_{ak}, D_{bk}, D_{ck}, D_{dk}$. Set tetrahedron occupancy $O_k = \max(D_{ak}, D_{bk}, D_{ck}, D_{dk})$ [S1, S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def deftet_inference(network, input_observation, initial_vertices, initial_tets):
    """
    network: Neural network h predicting offsets and occupancies.
    input_observation: Image or point cloud I.
    initial_vertices: N x 3 array of initial vertex positions in unit cube.
    initial_tets: K x 4 array of vertex indices for each tetrahedron.
    """
    # 1. Predict offsets and occupancies
    offsets = network.predict_offsets(initial_vertices, input_observation) # N x 3
    occupancies = network.predict_occupancies(initial_vertices, input_observation) # K
    
    # 2. Deform vertices
    deformed_vertices = initial_vertices + offsets
    
    # 3. Threshold occupancies
    threshold = 0.5 # Optimized on validation set
    occupied_tets = occupancies > threshold
    
    # 4. Extract surface faces
    # Identify faces shared by one occupied and one unoccupied tetrahedron
    surface_faces = []
    for face in initial_faces: # Precomputed list of unique faces from initial_tets
        tet_indices = get_tetrahedra_sharing_face(face) # Returns list of tet indices
        if len(tet_indices) == 2:
            t1, t2 = tet_indices
            if occupied_tets[t1] != occupied_tets[t2]:
                surface_faces.append(face)
                
    return deformed_vertices, surface_faces, occupancies

def deftet_render(deformed_vertices, surface_faces, camera_params, vertex_colors, vertex_visibilities):
    """
    Differentiable renderer for DEFTET.
    """
    # 1. Ray casting
    rays = generate_rays(camera_params)
    
    # 2. Intersection with faces
    # Find all hit faces for each ray, sorted by depth
    hit_faces_per_ray = []
    for ray in rays:
        hits = []
        for face in surface_faces:
            v0, v1, v2 = deformed_vertices[face]
            hit_point, depth = intersect_ray_face(ray, v0, v1, v2)
            if hit_point is not None:
                hits.append((face, depth, hit_point))
        hits.sort(key=lambda x: x[1])
        hit_faces_per_ray.append(hits)
        
    # 3. Rendering
    rendered_colors = []
    rendered_visibilities = []
    
    for hits in hit_faces_per_ray:
        accumulated_visibility = 1.0
        accumulated_color = [0.0, 0.0, 0.0]
        
        for face, depth, hit_point in hits:
            v0, v1, v2 = deformed_vertices[face]
            # Barycentric coordinates
            wa, wb, wc = compute_barycentric(hit_point, v0, v1, v2)
            
            # Interpolate attributes
            vis = wa * vertex_visibilities[v0] + wb * vertex_visibilities[v1] + wc * vertex_visibilities[v2]
            color = wa * vertex_colors[v0] + wb * vertex_colors[v1] + wc * vertex_colors[v2]
            
            # Face visibility in pixel
            face_vis = accumulated_visibility * vis
            
            # Accumulate
            accumulated_color += face_vis * color
            accumulated_visibility *= (1.0 - vis)
            
        rendered_colors.append(accumulated_color)
        rendered_visibilities.append(1.0 - accumulated_visibility) # Or sum of face visibilities as per source
        
    return rendered_colors, rendered_visibilities
```

## Subtopics

### [Tetrahedral Mesh Reconstruction for Emission Tomography](19357-tetrahedral-mesh-reconstruction-for-emission-tomography.md)
A method for image reconstruction on tetrahedral meshes optimized for emission computed tomography (ECT) with parallel beam geometry, where image intensities are defined at mesh nodes and linearly interpolated inside each tetrahedron. It differs from standard voxel-based reconstruction by using a deformable mesh that adapts node density to intensity gradients, thereby reducing noise in uniform regions while preserving boundary details. It builds on DEFTET [G].

### Tetrahedral Meshing (Learning-based)
A variant where a neural network is trained to predict deformation offset using a clean point cloud as input. During inference, the network provides an initial deformation, which is then refined via optimization [S1, unofficial]. This amortizes inference speed compared to pure optimization-based methods [S1, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** DEFTET is computationally efficient. On ShapeNet, it achieves Mean-IoU of 76.07% with 43.52ms inference time, compared to OccNet's 77.77% IoU with 866.54ms time. DEFTET is 14x faster than OccNet with similar accuracy [S1, S2, unofficial].
*   **Scaling:** The method scales with the number of tetrahedra $K$ and vertices $N$. Adaptive subdivision can be used to represent scene complexity [S1, S2, unofficial].
*   **Strengths:** High-fidelity reconstruction with lower memory footprint than voxels; bypasses aliasing (staircase pattern); represents arbitrary topology; outputs explicit mesh suitable for downstream tasks (physics simulation, editing); differentiable with respect to standard 3D reconstruction loss functions [S1, S2, unofficial].
*   **Limitations:** Requires tetrahedra to not flip during deformation to maintain validity; degenerate tetrahedra are expected to be avoided [S1, S2, unofficial].
*   **When to use:** 3D reconstruction from noisy point clouds, single images, and multi-view images with 3D or 2D supervision [S1, S2, unofficial].
*   **When not to use:** When strict topological constraints (e.g., fixed genus) are required and mesh validity is critical without regularization; when real-time performance is needed on extremely high-resolution scenes without adaptive subdivision.

## Background
DEFTET was introduced by Jun Gao, Wenzheng Chen, Tommy Xiang, Alec Jacobson, Morgan McGuire, and Sanja Fidler from NVIDIA, University of Toronto, and Vector Institute [S2, unofficial]. It builds upon the idea of deforming a regular (2D) grid geometry to better represent geometric structures in images presented in [14], and extends it to 3D geometric reasoning and 3D applications [S1, S2, unofficial]. The method was presented in the paper "Learning Deformable Tetrahedral Meshes for 3D Reconstruction" [S1, S2, unofficial].

## Sources
[S1] Learning Deformable Tetrahedral Meshes for 3D Reconstruction, https://arxiv.org/abs/2011.01437v2, fetched 2026-10-27 (unofficial)
[S2] Learning Deformable Tetrahedral Meshes for 3D ..., https://nv-tlabs.github.io/DefTet/files/main.pdf, fetched 2026-10-28 (unofficial)
