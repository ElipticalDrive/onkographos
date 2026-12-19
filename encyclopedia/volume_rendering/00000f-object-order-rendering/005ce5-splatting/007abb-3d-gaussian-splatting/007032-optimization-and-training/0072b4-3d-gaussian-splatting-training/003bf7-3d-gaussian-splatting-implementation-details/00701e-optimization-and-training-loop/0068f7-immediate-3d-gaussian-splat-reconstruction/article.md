# Immediate 3D Gaussian Splat Reconstruction

Also called: Immediate 3D Gaussian Splat Reconstruction Pipeline, Incremental 3D Gaussian Splatting Reconstruction, Incremental 3DGS with Loop Closure, Main Pipeline for Immediate 3D Gaussian Splat Reconstruction, Real-time 3DGS Reconstruction, Streaming 3D Gaussian Splatting Pipeline, Two-Level Matching 3DGS

## Overview
Immediate 3D Gaussian Splat Reconstruction is a streaming pipeline that processes an unordered sequence of RGB images to produce a real-time 3D Gaussian Splatting (3DGS) model [S1]. It solves the problem of incremental, pose-free reconstruction from unordered image collections by maintaining global consistency through loop closure and a covariance graph [S1]. Unlike batch optimization methods, it processes images one by one, optimizing Gaussian primitives and camera poses locally while detecting and correcting drift via loop closures [S1]. It sets itself apart from standard 3DGS training by integrating SLAM-like features (loop closure, bundle adjustment) directly into the Gaussian optimization loop, enabling real-time reconstruction with minimal delay [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A stream of unordered RGB images $\{I_1, I_2, \dots\}$ [S1].
*   **Output:** A 3D Gaussian Splatting reconstruction consisting of optimized Gaussian primitives and camera poses [S1].

**Data Structures:**
*   **Registered Keyframes ($M$):** A set of camera poses and images that have been successfully integrated into the reconstruction [S1].
*   **Covisibility Graph ($G_{\text{graph}}$):** Structured as a triple $(M, E, W)$, representing the set of registered keyframes, edges $E$ between them, and edge weights $W$ [S1].
*   **Active Gaussian Primitives ($G_{\text{prims}}$):** The set of 3D Gaussians currently in the scene [S1].
*   **Gaussian Hierarchy ($H$):** A hierarchical structure managing Gaussian primitives [S1].
*   **Shelf ($Shelf$):** A buffer for unmatched frames that could not be registered [S1].

**Parameters:**
*   $N=20$: The fixed number of keyframes selected for local bundle adjustment [S1].
*   $\tau_{lc} = 5$: The threshold for the minimum graph distance (hops) between clusters to trigger loop closure [S1].
*   $\tau_v$: The threshold for the minimum number of valid matching pairs required to trigger loop closure [S1].
*   Welding Window ($W$): Defined as the union of the top $N/2$ keyframes from cluster $C_1$ and the top $N/2$ keyframes from cluster $C_2$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def main_pipeline(image_stream):
    # 1. Initialize data structures
    M = set()          # Registered keyframes
    G_graph = (set(), set(), set()) # Covisibility graph (M, E, W)
    G_prims = set()    # Active Gaussian primitives
    H = set()          # Gaussian hierarchy
    Shelf = set()      # Shelved unmatched frames

    # 2. Bootstrap the reconstruction
    # Process the first 8 well-connected keyframes to initialize the system
    bootstrap_keyframes = get_first_8_well_connected_images(image_stream)
    for I_q in bootstrap_keyframes:
        process_image(I_q, M, G_graph, G_prims, H, Shelf)

    # 3. Process remaining images
    for I_q in image_stream:
        process_image(I_q, M, G_graph, G_prims, H, Shelf)

    # 4. Process remaining shelved frames after capture ends
    process_shelved_frames(Shelf, M, G_graph, G_prims, H)

def process_image(I_q, M, G_graph, G_prims, H, Shelf):
    # Two-Level Matching
    V, K_prime = TwoLevelMatching(I_q, M)

    # If no matches, shelve the frame
    if not V:
        Shelf.add(I_q)
        return

    # Update Covisibility Graph
    UpdateGraph(G_graph, I_q, V)

    # Loop Detection
    loop, C1, C2 = LoopDetection(I_q, K_prime, G_graph)

    # Select Keyframes for Local BA
    S = SelectKeyframes({I_q}, G_graph, N=20)

    # Local Bundle Adjustment
    LocalBA(S)

    # Loop Closure Handling
    if loop:
        WeldingBA(C1, C2, G_graph)
        BackbonePropagation(G_graph, C1, C2, G_prims)

    # Place New Gaussians
    PlaceGaussians(I_q, G_graph)

    # Update Registered Set
    M.add(I_q)

    # Update Hierarchy
    UpdateHierarchy(G_graph, H, I_q)

    # Optimize Gaussians
    OptimizeGaussians(M, G_graph)

    # Retry Shelved Frames
    RetryShelved(Shelf, M, G_graph)

def process_shelved_frames(Shelf, M, G_graph, G_prims, H):
    # Process remaining shelved frames starting from best VPR match
    sorted_shelf = sort_by_vpr_match(Shelf, M)
    for I_s in sorted_shelf:
        process_image(I_s, M, G_graph, G_prims, H, Shelf)

# Helper functions (implementation details not fully specified in sources)
def TwoLevelMatching(I_q, M):
    # [S1] Two-level matching strategy to establish correspondences.
    pass

def UpdateGraph(G_graph, I_q, V):
    # [S1] Updates the covisibility graph with new image and correspondences.
    pass

def LoopDetection(I_q, K_prime, G_graph):
    # [S1] Detects disjoint clusters and checks loop closure conditions.
    pass

def SelectKeyframes(I_q, G_graph, N=20):
    # [S1] Selects N keyframes from the neighborhood based on covisibility.
    pass

def LocalBA(S):
    # [S1] Fast bundle adjustment restricting landmark observations to covisibility subsets.
    pass

def WeldingBA(C1, C2, G_graph):
    # [S1] Optimizes poses in the welding window using similarity transformation.
    pass

def BackbonePropagation(G_graph, C1, C2, G_prims):
    # [S1] Propagates pose corrections along a backbone path and updates Gaussians.
    pass

def PlaceGaussians(I_q, G_graph):
    # [S1] Instantiates new Gaussian primitives for the current image.
    pass

def UpdateHierarchy(G_graph, H, I_q):
    # [S1] Updates the Gaussian hierarchy with the new image.
    pass

def OptimizeGaussians(M, G_graph):
    # [S1] Optimizes Gaussians in the registered set using the graph.
    pass

def RetryShelved(Shelf, M, G_graph):
    # [S1] Attempts to process shelved frames if matching similarity improves.
    pass
```

**Detailed Steps:**
1.  **Initialization:** Initialize registered keyframes $M$, covisibility graph $G_{\text{graph}}$, active Gaussian primitives $G_{\text{prims}}$, Gaussian hierarchy $H$, and shelf $Shelf$ [S1].
2.  **Bootstrap:** Process the first 8 well-connected keyframes to initialize the reconstruction [S1].
3.  **Two-Level Matching:** For each incoming image $I_q$, compute feature matches $V$ and keyframe indices $K'$ using TwoLevelMatching against $M$ [S1]. This involves extracting MixVPR and XFeat features for four rotations (0°, 90°, 180°, 270°) [S1]. XFeat keypoints are extracted only in the upright image, but features are sampled in all four rotated images [S1]. MixVPR detects orientation to select corresponding XFeat features for matching [S1].
4.  **Shelving:** If no matches are found ($V = \emptyset$), add $I_q$ to $Shelf$ and skip further processing [S1].
5.  **Graph Update:** Update the covisibility graph $G_{\text{graph}}$ with $I_q$ and $V$ [S1].
6.  **Loop Detection:** Call LoopDetection on $I_q$, $K'$, and $G_{\text{graph}}$, returning a boolean loop flag and two clusters $C_1, C_2$ [S1].
7.  **Keyframe Selection:** Select a subset of keyframes $S$ for optimization, specifying $N=20$ keyframes [S1].
8.  **Local Bundle Adjustment:** Perform local bundle adjustment on $S$ [S1]. To scale to $N=20$, allow each landmark to be observed by a fixed subset of keyframes in the local window, selected based on covisibility, rather than all keyframes [S1].
9.  **Loop Closure:** If a loop is detected, execute WeldingBA on clusters $C_1$ and $C_2$ [S1].
    *   **Anchor Selection:** Select the most connected keyframes $I_{a1}$ and $I_{a2}$ from $C_1$ and $C_2$ respectively, based on their connection count $c(I, W)$ to the welding window $W$ [S1].
    *   **Transformation:** Estimate scale change $s_\Delta$ from landmark depth variations and compose it with the rigid transform $T_\Delta$ to get $S_\Delta = \text{Sim3}(T_\Delta, s_\Delta)$ [S1].
    *   **Welding:** Optimize poses in the welding window $W = S^{N/2}_{C1} \cup S^{N/2}_{C2}$ [S1].
10. **Backbone Propagation:** Propagate corrections through the graph using BackbonePropagation [S1].
    *   **Backbone Path:** Build a backbone path $B$ between $I_{a1}$ and $I_{a2}$ using Dijkstra's algorithm on $G_{\text{graph}}$, finding the path with the smallest cumulative edge weights [S1].
    *   **Interpolation:** For each backbone node $I_b$, calculate the weight $\alpha(I_b) = \frac{d_G(I_b, I_{a2})}{d_G(I_{a1}, I_{a2})}$ [S1]. Interpolate the similarity transformation $S_\Delta$ along the backbone using $\alpha(I_b)$ [S1]. Rotations are interpolated using 6D representation, and scale is interpolated linearly: $s_{\Delta,b} = s_\Delta^{\alpha(I_b)}$ [S1].
    *   **Trajectory Propagation:** For keyframes $I_i$ not in $W$, find the closest backbone node $I_b^*$ in terms of geodesic distance, and apply the transformation: $T_i^{\text{new}} = S_{\Delta,b^*} \circ T_i^{\text{old}}$ [S1].
11. **Gaussian Placement:** Place new Gaussian primitives for $I_q$ into the scene [S1].
12. **Update Registered Set:** Add $I_q$ to $M$ [S1].
13. **Update Hierarchy:** Update $H$ based on $G_{\text{graph}}$ and $I_q$ [S1].
14. **Optimize Gaussians:** Optimize $G_{\text{prims}}$ using $M$ and $G_{\text{graph}}$ [S1].
15. **Retry Shelved:** Attempt to process previously shelved frames using the updated state [S1]. Continuously compute the best MixVPR match between shelved frames and $M$ [S1]. If the best match cosine similarity is above the last registered image's similarity, attempt to add the shelved frame [S1].

**Edge Cases and Pitfalls:**
*   **Variable Name Collision:** The source pseudocode uses $G$ for both the covisibility graph and active Gaussian primitives [S1]. Implementers must distinguish them (e.g., $G_{\text{graph}}$ vs $G_{\text{prims}}$) to avoid overwriting [S1].
*   **Accumulated Drift:** Drift causes Gaussians to be optimized slightly wrong, introducing spiky artifacts and superimposition [S1]. This is handled by loop closure and Gaussian relocation [S1].
*   **Memory Constraints:** AnySplat runs out of memory on an H100 on StaticHikes due to VRAM limitations and image size constraints (448x448) [S1].

## Operating characteristics
*   **Time Complexity:** The method scales linearly with the number of keyframes in the local window for bundle adjustment, unlike previous fast BA solutions that scale quadratically [S1]. The delay between capture and processing start is kept below the time to handle two keyframes (<0.8 s) [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:**
    *   **MipNeRF360:** PSNR 26.29, SSIM 0.839, LPIPS 0.241 in 0:01:17 [S1].
    *   **TUM:** PSNR 24.51, SSIM 0.861, LPIPS 0.174 in 0:01:36 [S1].
    *   **StaticHikes:** PSNR 23.78, SSIM 0.760, LPIPS 0.242 in 0:01:49 [S1].
*   **Strengths:** Real-time incremental reconstruction, handles unordered images, robust to rotation via two-level matching, corrects drift via loop closure [S1].
*   **Limitations:** Requires initial bootstrap of 8 keyframes [S1].
*   **When to Use:** Immediate/incremental 3D reconstruction from unordered image collections, specifically targeting pose-free methods and large-scale scenes [S1].
*   **When Not to Use:** Not given in the sources.

## Background
*   **Origin:** The method is described in "Immediate 3D Gaussian Splat Reconstruction of Unordered Input with Global Consistency" by Andreas Meuleman, Linus Franke, Boris Zhestiankin, Camille Montemagni, and George Drettakis [S1].
*   **History:** It builds on previous fast BA solutions [Meuleman et al. 2025] which were efficient only for small problems ($N=5$) and did not scale [S1]. This method addresses the scaling issue by restricting landmark observations to a covisibility-based subset [S1].
*   **Usage:** Used for immediate/incremental 3D reconstruction from unordered image collections, specifically targeting pose-free methods and large-scale scenes [S1].

## Sources
[S1] Immediate 3D Gaussian Splat Reconstruction of Unordered Input with Global Consistency, https://doi.org/10.1145/3799902.3811167, fetched 2026-10-26
