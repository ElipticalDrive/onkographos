# Neural Geometric Level of Detail

Also called: Neural Geometric LOD, Neural LOD, SVO-based Neural SDF with LOD

## Overview
Neural Geometric Level of Detail (NGLD) is a neural representation for implicit 3D shapes that uses a Sparse Voxel Octree (SVO) to store learned feature vectors, enabling adaptive multi-level detail (LOD) and real-time rendering via sparse sphere tracing [S1]. It sets itself apart from its siblings, such as [MLP Neural Fields](3854-mlp-neural-fields.md) and [Hash Grid Neural Fields](3855-hash-grid-neural-fields.md), by decoupling geometric complexity from network size: instead of using a single large MLP to encode the entire shape, NGLD uses small, shallow MLPs (decoders) for each LOD, with the spatial detail encoded in the SVO feature volume [S1]. This allows geometric accuracy to scale with memory usage while maintaining constant inference cost per query, solving the problem of prohibitively expensive rendering in standard neural SDFs [S1].

## How it works
**Inputs and Outputs:**
- **Input:** A 3D query point $\mathbf{x} \in \mathbb{R}^3$ and a continuous LOD level $\tilde{L} \ge 1$ [S1].
- **Output:** A signed distance value $\hat{d}_{\bar{L}}$ representing the distance from $\mathbf{x}$ to the implicit surface [S1].

**Data Structures:**
1.  **Sparse Voxel Octree (SVO):**
    -   Spans a bounding volume $B = [-1, 1]^3$ [S1].
    -   Nodes are allocated only if they contain surface geometry [S1].
    -   Each voxel $V$ at level $l$ holds 8 learnable feature vectors $\mathbf{z}_V^{(j)} \in \mathbb{R}^m$ at its corners ($j=0..7$) [S1].
    -   Features are shared between neighboring voxels [S1].
    -   Resolution at level $L$ is $r_L = r_0 \cdot 2^L$, with initial resolution $r_0 = 4$ [S1].
    -   Maximum depth $L_{max}$ is typically 5 or 6 depending on geometry complexity [S1].
    -   Memory impact: $M = (m+1)|V_{1:L_{max}}|$ bytes, where $|V_{1:L_{max}}|$ is the number of allocated voxels and $m+1$ accounts for feature dimension and Z-order indexing [S1].
2.  **Decoders:**
    -   A set of shallow MLPs $f_{\theta_L}$ for each LOD level $L \in \{1, \dots, L_{max}\}$ [S1].
    -   Each decoder has a single hidden layer with dimension $h=128$, ReLU activation, and no activation on the output layer [S1].
    -   Parameters $\theta_{1:L_{max}}$ are optimized jointly [S1].

**Algorithm Steps:**

1.  **Feature Aggregation:**
    Given query point $\mathbf{x}$ and target LOD $L$:
    1.  Traverse the SVO up to level $L$ to identify all voxels $V_{1:L} = \{V_1, \dots, V_L\}$ containing $\mathbf{x}$ [S1].
    2.  For each level $l \in \{1, \dots, L\}$, compute the per-voxel shape vector $\boldsymbol{\psi}(\mathbf{x}; l, \mathcal{Z})$ by trilinearly interpolating the corner features $\mathbf{z}_V^{(j)}$ of the voxel $V$ at level $l$ that contains $\mathbf{x}$ [S1].
    3.  Sum the features across all levels to obtain the aggregated feature vector:
        $$ \mathbf{z}(\mathbf{x}; L, \mathcal{Z}) = \sum_{l=1}^{L} \boldsymbol{\psi}(\mathbf{x}; l, \mathcal{Z}) $$
    4.  Concatenate $\mathbf{x}$ and $\mathbf{z}$ and pass to the MLP for level $L$:
        $$ \hat{d}_L = f_{\theta_L}([\mathbf{x}, \mathbf{z}(\mathbf{x}; L, \mathcal{Z})]) $$
        where $[\cdot, \cdot]$ denotes concatenation [S1].

2.  **Continuous LOD Blending:**
    To support a continuous LOD $\tilde{L} \ge 1$:
    1.  Calculate $L^* = \lfloor \tilde{L} \rfloor$ and $\alpha = \tilde{L} - \lfloor \tilde{L} \rfloor$ [S1].
    2.  Compute the blended distance:
        $$ \hat{d}_{\bar{L}} = (1 - \alpha) \hat{d}_{L^*} + \alpha \hat{d}_{L^*+1} $$
    Note: This blending works only for SDFs [S1].

3.  **Interactive Rendering (Sparse Sphere Tracing):**
    1.  **Pre-frame Ray-SVO Intersection:**
        -   For each ray $\mathbf{r}(t) = \mathbf{x}_0 + t\mathbf{d}$, perform a sparse ray-octree intersection to retrieve every voxel $V$ at each resolution $l$ that intersects the ray [S1].
        -   Store ray index, voxel position, parent voxel, and pointers to the 8 corner feature vectors $\mathbf{z}_V^{(j)}$ in a list $V_l(\mathbf{r})$ [S1].
        -   Pointers are precalculated by iterating all voxels and finding indices to features [S1].
    2.  **Adaptive Ray Stepping:**
        -   Initialize current point $\mathbf{x}_k$ (ray origin) [G].
        -   Determine target LOD $\tilde{L}$ based on distance to object (depth heuristic) [S1].
        -   Perform ray-AABB intersection against voxels in the target LOD level $L$ to find the first voxel $V^*_L$ that hits [S1].
        -   If $\mathbf{x}_k$ is not in $V^*_L$, advance $\mathbf{x}_k$ to the ray-AABB intersection point [S1].
        -   If $\mathbf{x}_k$ is inside $V^*_L$:
            1.  Recursively retrieve parent voxels $V^*_l$ for coarser levels $l \in \{1, \dots, L-1\}$ [S1].
            2.  Sum trilinearly interpolated features at each node to get $\mathbf{z}(\mathbf{x}_k; L, \mathcal{Z})$ [S1].
            3.  Pass to MLP $f_{\theta_L}$ to get conservative distance $d_b^L$ [S1].
            4.  Step: $\mathbf{x}_{k+1} = \mathbf{x}_k + d_b^L \cdot \mathbf{d}$ [S1].
        -   If $\mathbf{x}_{k+1}$ is in empty space, skip to the next voxel in $V_L(\mathbf{r})$. If inside a voxel, repeat sphere trace step [S1].

4.  **Sparse Ray-Octree Intersection (Parallel Traversal):**
    Iterative, parallel, breadth-first octree traversal [S1]:
    1.  Initialize $N^{(0)}_i$ with the root node for each ray $i$ [S1].
    2.  For level $l$ from 0 to $L$:
        a.  $D = \text{DECIDE}(\mathbf{R}, N^{(l)}, l)$ returns a binary list $D_j=1$ if ray intersects voxel $j$ [S1].
        b.  $S = \text{EXCLUSIVESUM}(D)$ [S1].
        c.  If $l=L$, $N^{(l)} = \text{COMPACTIFY}(N^{(l)}, D, S)$ [S1].
        d.  Else, $N^{(l+1)} = \text{SUBDIVIDE}(N^{(l)}, D, S)$ [S1].
    3.  Result is a compact, depth-ordered list of ray-voxel intersections [S1].

**Training:**
1.  Compute individual losses at each level $L$ [S1].
2.  Sum losses across levels:
    $$ J(\theta, \mathcal{Z}) = \mathbb{E}_{\mathbf{x}, d} \sum_{L=1}^{\max} \| f_{\theta_L}([\mathbf{x}, \mathbf{z}(\mathbf{x}; L, \mathcal{Z})]) - d \|^2 $$
3.  Stochastically optimize loss w.r.t. $\theta_{1:L_{max}}$ and $\mathcal{Z}$ [S1].
4.  Estimate expectation with importance sampling using a mixture of:
    -   Uniform samples in $B = [-1, 1]^3$.
    -   Surface samples.
    -   Perturbed surface samples [S1].
5.  Dataset preparation: Normalize mesh, remove internal triangles, sign distances with ray stabbing (following DualSDF) [S1].

**Parameters:**
-   Feature vector dimension $m = 32$ [S1].
-   MLP hidden layer dimension $h = 128$ [S1].
-   Initial resolution $r_0 = 4$ [S1].
-   Maximum octree depth $L_{max} \in \{5, 6\}$ depending on geometry complexity [S1].
-   Voxel features $\mathbf{z}$ initialized with Gaussian prior $\sigma = 0.01$ [S1].
-   Inference parameters fixed at 4737 floats across all resolutions [S1].
-   Decoder storage impact: 90 KB [S1].

**Edge Cases and Pitfalls:**
-   **Level Blending:** Only works for SDFs. Does not work well for density/occupancy and is ill-defined for meshes and point clouds [S1].
-   **Non-metric SDFs:** Models like "Oldcar" do not satisfy the Eikonal equation $|\nabla f|=1$ and contain discontinuities. Standard methods fail, but NGLD can handle them if sampled correctly [S1].
-   **Low LOD Quality:** At the lowest LOD, the surface extractor struggles to reconstruct good surfaces because features become high-level and complex [S1].
-   **Scaling:** Scaling to extremely large scenes or very thin, volume-less geometry is difficult due to dependence on training point samples [S1].
-   **Animation:** Traditional animation/deformation is not easily supported [S1].
-   **Empty Space:** Proper handling of distance queries in empty space is required since the SVO is sparse [S1].

## Subtopics

### [Neural Prefiltering for Correlation-Aware Levels of Detail](23328-neural-prefiltering-for-correlation-aware-levels-of-detail.md)
A physically-based rendering method that decomposes global light transport into a learned intra-voxel visibility function and a learned average intra-voxel throughput, enabling multi-scale rendering without light leaks. It sets itself apart by retaining visibility correlations in the distribution of prefiltered geometry through local intra-regional aggregation, whereas alternatives like Hybrid LoD suffer from blurring and undesired brightening at lower resolutions.

## Operating characteristics
-   **Time Complexity:** Rendering speed is 2–3 orders of magnitude faster than previous neural SDF methods. Specifically, it is close to 100× faster than DeepSDF, 50× faster than Fourier Feature Networks (FFN), and over 500× faster than NeRF in frametimes [S1].
-   **Memory Complexity:** Memory usage scales with the number of allocated voxels in the SVO. Storage is calculated as $M = (m+1)|V_{1:L_{max}}|$ bytes plus decoder size (90 KB) [S1].
-   **Performance:** On TurboSquid, recovers fine details with speeds 50× faster than FFN and comparable to Neural Implicits (NI) [S1]. Sparse frametimes are >100× faster than DeepSDF [S1].
-   **Strengths:** Real-time rendering of high-fidelity neural SDFs; state-of-the-art geometry reconstruction quality; adaptive LOD; constant inference cost (4737 floats) regardless of resolution; smooth blending between LODs [S1].
-   **Limitations:** Bottleneck is MLP inference and memory I/O, not ray-octree intersection; difficult to scale to extremely large scenes or thin geometry; not easily animatable/deformable; low LOD quality degradation [S1].
-   **When to use:** Real-time rendering of complex implicit shapes, scene reconstruction, ultra-precise robotics path planning, interactive content creation [S1].
-   **When not to use:** When non-metric SDFs with discontinuities are required without careful sampling; when animation/deformation is a primary requirement; when extremely large-scale scenes with sparse geometry are needed [S1].

## Background
-   **Origin:** Introduced by Towaki Takikawa, Joey Litalien, Kangxue Yin, Karsten Kreis, Charles Loop, Derek Nowrouzezahrai, Alec Jacobson, Morgan McGuire, and Sanja Fidler from NVIDIA, University of Toronto, McGill University, and Vector Institute [S1].
-   **Paper:** "Neural Geometric Level of Detail: Real-time Rendering with Implicit 3D Shapes" [S1].
-   **History:** Prior works like DeepSDF used large fixed-size MLPs, making real-time rendering impractical due to the high cost of sphere tracing (up to 100 queries per ray) [S1]. NGLD addresses this by using an octree-based feature volume with shallow MLPs, enabling real-time performance for the first time [S1].

## Sources
[S1] Neural Geometric Level of Detail: Real-time Rendering with Implicit 3D Shapes, https://doi.org/10.1109/cvpr46437.2021.01120, fetched 2026-10-26
