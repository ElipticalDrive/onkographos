# Neural Dual Contouring

Also called: Chen et al, NDC, SDC, Self-Supervised Dual Contouring, UNDC, Unoriented Neural Dual Contouring, Unsigned Neural Dual Contouring

## Overview
Neural Dual Contouring (NDC) is a data-driven mesh reconstruction method that replaces the hand-crafted Quadratic Error Function (QEF) minimization of classical Dual Contouring with a neural network to predict vertex positions [S4]. It solves the problem of reconstructing high-quality meshes from implicit fields (such as Signed Distance Fields or voxelized occupancy grids) without requiring explicit surface gradients as input [S4]. Unlike its siblings, NDC eliminates the need for solving linear systems or estimating normals from the input field, allowing it to produce meshes with better tessellation quality and handle open surfaces directly, although it cannot reconstruct object parts thinner than one voxel due to its reliance on sign prediction [S4].

## How it works
NDC operates on a discretized domain (typically a regular grid) where each cell contains scalar values or occupancy states at its vertices [G]. The method predicts a single vertex inside each grid cell intersecting the isosurface, rather than on cell edges [G]. The core mechanism replaces the QEF solver with a neural network that predicts vertex locations and edge crossings directly from the input field [S4].

### Inputs and Outputs
*   **Input:** An implicit representation $I$, which can be a Signed Distance Field (SDF) grid, an Unsigned Distance Field (UDF) grid, a binary voxel grid, or a point cloud [S4]. For grid inputs, the function $\Phi$ is sampled at grid vertices $X$ into a tensor [S4].
*   **Output:** A mesh $\mathcal{M}$ consisting of vertices $\mathcal{V}$ and faces $\mathcal{F}$ [S4].

### Data Structures
*   **Grid:** A 3D regular grid of size $L \times M \times N$.
*   **Vertex Prediction Tensor:** Output of the vertex network, shape $(L-1) \times (M-1) \times (N-1) \times 3$, representing one vertex per grid cell [S2].
*   **Sign/Crossing Flags:** Binary indicators per cell edge determining connectivity [S4].

### Algorithm Steps

1.  **Input Processing:**
    *   For SDF/UDF inputs, sample the function at grid vertices [S4].
    *   For Point Cloud inputs, encode local point clouds using PointNet++ and regular grid processing using 3D CNNs [S4].

2.  **Sign Prediction (Connectivity Extraction):**
    *   Predict grid signs $\mathcal{S}$ using a neural network $f_{\mathcal{S}}$ taking input $I$ and lattice $G$ [S4].
    *   Alternatively, for SDF inputs, signs can be derived directly from the input SDF values at lattice locations, which is extremely efficient [S4].
    *   Identify adjacent grid nodes $g_i, g_j$ with opposite signed distance signs ($f(g_i) \neq f(g_j)$) to determine intersected edges [S2].

3.  **Vertex Prediction:**
    *   Use a 3D Convolutional Neural Network (CNN) $f_{\mathcal{V}}$ (or $h_{\phi}$) to predict vertex positions $\mathcal{V}$ [S4].
    *   The network takes the grid of signed distance values (or other input $I$) as input [S2].
    *   The output is a single point per grid cell [S2].
    *   For SDF inputs, the network $V$ has 6 layers: the first 3 layers have kernel size $3 \times 3 \times 3$, and the last 3 layers have kernel size $1 \times 1 \times 3$, resulting in an overall receptive field of $7 \times 7 \times 7$ [S4].
    *   Leaky ReLU activation is used in all hidden layers; sigmoids are used at the output layer to ensure the predicted vertex remains within the cell bounds [S4].
    *   For UNDC on SDFs, the same architecture is used for sign prediction $F$ as for vertex prediction $V$ [S4].

4.  **Face Generation:**
    *   Generate faces $\mathcal{F}$ using the XOR of predicted signs on connected vertices, identical to classical Dual Contouring [S4].
    *   A quadrilateral face is constructed in cells incident on every edge $e_{ij}$ connecting grid nodes of different signs: $\text{sign}(f(g_i)) \neq \text{sign}(f(g_j))$ [S2].
    *   The method produces exactly one vertex per grid cell and one quad for each grid edge intersection [S4].

5.  **Triangulation:**
    *   Triangulate the resulting quadrilaterals by joining the top-left and bottom-right vertices as a convention [S2].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def neural_dual_contouring(grid, vertex_net, sign_net=None):
    """
    grid: 3D list of shape (L, M, N) containing SDF, UDF, or occupancy values.
    vertex_net: Function returning 3D list of shape (L-1, M-1, N-1, 3) predicting vertex positions.
    sign_net: Optional function returning probabilities. If None, signs are derived from grid.
    Returns:
    vertices: 3D list of shape (L-1, M-1, N-1, 3)
    faces: List of lists of 3 vertex coordinates forming triangles
    """
    L, M, N = len(grid), len(grid[0]), len(grid[0][0])
    
    # Step 1: Determine signs
    if sign_net is not None:
        signs = [[[sign_net(grid[i][j][k]) > 0.5 for k in range(N)] for j in range(M)] for i in range(L)]
    else:
        signs = [[[grid[i][j][k] > 0 for k in range(N)] for j in range(M)] for i in range(L)]
        
    # Step 2: Predict vertices per cell
    verts = vertex_net(grid)
    
    faces = []
    
    # Step 3: Find crossing edges and build faces
    for axis in range(3):
        if axis == 0:
            range_x = range(L - 1)
            range_y = range(M)
            range_z = range(N)
        elif axis == 1:
            range_x = range(L)
            range_y = range(M - 1)
            range_z = range(N)
        else:
            range_x = range(L)
            range_y = range(M)
            range_z = range(N - 1)
            
        for x in range_x:
            for y in range_y:
                for z in range_z:
                    # Node indices for the edge
                    if axis == 0:
                        n1, n2 = (x, y, z), (x+1, y, z)
                    elif axis == 1:
                        n1, n2 = (x, y, z), (x, y+1, z)
                    else:
                        n1, n2 = (x, y, z), (x, y, z+1)
                        
                    if signs[n1[0]][n1[1]][n1[2]] != signs[n2[0]][n2[1]][n2[2]]:
                        # Edge crosses isosurface
                        # Find incident cells
                        cx = min(n1[0], n2[0])
                        cy = min(n1[1], n2[1])
                        cz = min(n1[2], n2[2])
                        
                        # The 4 cells sharing this edge
                        cells = []
                        for dx in (0, 1):
                            for dy in (0, 1):
                                for dz in (0, 1):
                                    if 0 <= cx+dx < L-1 and 0 <= cy+dy < M-1 and 0 <= cz+dz < N-1:
                                        cells.append((cx+dx, cy+dy, cz+dz))
                                        
                        # Collect vertices
                        cell_verts = [verts[c[0]][c[1]][c[2]] for c in cells]
                        
                        # Order vertices to form a consistent quad around the edge
                        if axis == 0:
                            cell_verts.sort(key=lambda v: (v[1], v[2]))
                        elif axis == 1:
                            cell_verts.sort(key=lambda v: (v[0], v[2]))
                        else:
                            cell_verts.sort(key=lambda v: (v[0], v[1]))
                            
                        # Form quad from 4 vertices
                        if len(cell_verts) == 4:
                            v0, v1, v2, v3 = cell_verts
                            faces.append([v0, v1, v2])
                            faces.append([v0, v2, v3])
                            
    return verts, faces
```

### Parameters
*   **Network Architecture:** 6-layered 3D CNN for SDF inputs [S2]. First 3 layers: $3 \times 3 \times 3$ kernels. Last 3 layers: $1 \times 1 \times 3$ kernels [S4].
*   **Channels:** 64 channels in hidden layers [S4].
*   **Activation:** Leaky ReLU in hidden layers, Sigmoid in output layer [S4].
*   **Scaling Factor:** $\sigma = 10$ for the final scaled-sigmoid layer to facilitate learning [S2].
*   **Receptive Field:** $7 \times 7 \times 7$ for SDF inputs [S4]. For Voxelized Occupancy inputs, 7 layers of $3 \times 3 \times 3$ convolutions are used, resulting in a $15 \times 15 \times 15$ receptive field [S4].
*   **Training:** ADAM optimizer, learning rate 0.0001, 200 epochs [S2].

### Edge Cases and Pitfalls
*   **Thin Features:** Methods relying on sign differences (MC, NMC, NDC) cannot reconstruct object parts thinner than one voxel [S4]. UNDC can produce thin sheet faces in these regions by predicting the existence of dual faces rather than relying solely on sign prediction [S4].
*   **Noisy SDFs:** Using normal loss during training causes instability when the evaluated SDF is noisy [S3].
*   **Ill-defined QEF:** Standard Dual Contouring QEF minimization is ill-defined in particular scenarios and susceptible to irregularities in input SDF, leading to poor triangulation quality [S2]. NDC avoids this by using a learned network [S1].

## Subtopics

### [SDC Training & Regularization Setup](4563-sdc-training-regularization-setup.md)
Self-Supervised Dual Contouring (SDC) defines a self-supervised training pipeline for Neural Dual Contouring, utilizing Curriculum DeepSDF as the Deep Implicit Network (DIN). It solves the problem of reconstructing implicit surfaces from rendered images of known 3D shapes by jointly training an encoder and an implicit field. It is distinguished from standard DIN training by the late-stage application of a mesh-based regularization term that aligns the predicted Signed Distance Field (SDF) with the geometry extracted via SDC, rather than relying solely on external SDF supervision. SDC uses two self-supervised losses: Distance Loss ($\mathcal{L}_D$) and Normal Consistency Loss ($\mathcal{L}_N$).

### Mask Definitions (MS, MV, MF)
Binary masks ($M_S, M_V, M_F$) flag grid cells or edges for specific contouring operations based on input type (SDF/UDF grid, binary voxel, or point cloud) [S4].
*   **MV (Vertex Mask):** For NDC on SDF, set to 1 if corner vertices have different signs in ground truth SDF [S4]. For UNDC, set to 1 if any edge intersects the ground truth shape [S4].
*   **MS (Sign Mask):** For SDF grid input in NDC, not needed as signs are direct [S4].
*   **MF (Face Mask):** For SDF/UDF input in UNDC, set to 1 if both end vertices have signed distances < 1 [S4]. For binary voxel input in UNDC, set to 1 if all four adjacent cells are occupied [S4]. For point cloud input in UNDC, set to 1 for edges within 3 units (Manhattan distance) to the closest point cloud point [S4].

## Operating characteristics
*   **Time Complexity:** Inference is a single forward pass through the neural network, making it significantly faster than iterative optimization methods. Pre-processing time for SDC is 2.7e-3 seconds per shape for a $64^3$ grid, compared to 9.0 seconds for NDC and UNDC [S2].
*   **Memory Complexity:** The network weights are small (1MB) due to 64 channels [S4]. The output tensor size is proportional to the grid resolution $(L-1)(M-1)(N-1) \times 3$ [S2].
*   **Performance:** On the ABC dataset with $64^3$ SDF input, UNDC achieves CD 0.930 ($\times 10^{-5}$), NC 0.974, and Inference time 0.051s [S4]. SDC achieves CD=9.1, NC=72.8, SSIM=88.5 on ShapeNet [S2].
*   **Strengths:** Does not require surface gradients as input [S4]. Produces meshes with better tessellation quality [S4]. Can produce open surfaces with boundaries directly [S4]. Robust to irregularities in input SDF [S2].
*   **Limitations:** Cannot reconstruct object parts thinner than one voxel (for standard NDC) [S4]. Requires training on large datasets of meshes; results depend on training data characteristics [S1].

## Background
Neural Dual Contouring (NDC) was introduced by Chen et al. in 2022 [S4]. It updates classic Dual Contouring by learning vertex placement from datasets of meshes, using wider stencils of SDF data for inference compared to classic methods [S1]. The role of the QEF is entirely replaced by a learned network, obviating the need for Hermite input [S1]. It is trained on the ABC CAD dataset [S4] and tested on ABC, Thingi10K, FAUST, MGN, and Matterport3D datasets [S4].

## Sources
[S1] Dual Contouring of Signed Distance Data, https://arxiv.org/pdf/2604.00157, fetched 2026-10-26
[S2] Self-Supervised Dual Contouring, https://doi.org/10.1109/cvpr52733.2024.00448, fetched 2026-10-26
[S3] Self-Supervised Dual Contouring, https://inria.hal.science/hal-04590906v1, fetched 2026-10-26
[S4] Neural Dual Contouring, https://arxiv.org/abs/2202.01999v3, fetched 2026-10-26
