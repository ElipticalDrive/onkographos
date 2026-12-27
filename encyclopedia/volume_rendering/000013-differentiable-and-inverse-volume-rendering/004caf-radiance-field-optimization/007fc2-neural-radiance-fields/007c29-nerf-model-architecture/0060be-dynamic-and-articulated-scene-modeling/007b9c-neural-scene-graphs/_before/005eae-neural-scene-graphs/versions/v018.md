# Neural Scene Graphs

## Overview
Neural Scene Graphs (NSG) is a method for novel view synthesis from monocular videos that decomposes a dynamic scene containing multiple independent rigidly moving objects into a learned hierarchical scene graph [S1, unofficial][S2]. Unlike methods that encode the entire scene into a single static network, NSG decouples object transformations and scene representations, allowing for the rendering of unseen object arrangements and facilitating background-foreground decomposition [S2]. It is specifically designed for ego-vehicle views where objects move rigidly and independently [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of video frames (ego-vehicle views) and corresponding annotated tracking data for rigidly moving objects [S1, unofficial][S2].
*   **Outputs:** A rendered image for a novel camera pose and object configuration; the learned scene graph parameters [S1, unofficial][S2].

**Data Structures:**
The scene is represented as a directed acyclic graph $S$ [S2]:
$$ S = \langle W, C, F, L, E \rangle $$
*   $W$: The root node representing the global world space [S2].
*   $C$: The camera node [S2].
*   $F$: A set of representation nodes (neural networks) for the background and each object class [S2].
*   $L$: A set of latent descriptors for specific object instances [S2].
*   $E$: A set of edges representing affine transformations or property assignments [S2].

**Edges:**
Edges $E$ connect nodes $u$ to $v$ [S2]:
$$ E = \{ e_{u,v} \in \{ \mathbf{I}, M_{uv} \} \} $$
where $M_{uv}$ is an affine transformation matrix [S2]:
$$ M_{uv} = \begin{bmatrix} R & t \\ 0 & 1 \end{bmatrix}, \quad R \in \mathbb{R}^{3 \times 3}, t \in \mathbb{R}^3 $$
*   Edges from the root $W$ to object/camera nodes define the transformation between global world space and local object/camera space, denoted $T^W_v$ [S2].
*   Edges between an object node and its shared representation model $F$ assign a non-uniform scaling matrix $S_o$ to handle different scales of the same object type [S2].

**Representation Models:**
*   **Background:** A single neural radiance field $F_{\theta_{bckg}}$ approximates static parts. It uses sparse planes (parallel to the image plane) instead of a volume, creating a 2.5D representation [S1, unofficial][S2].
    $$ F_{\theta_{bckg}}: (\mathbf{x}, \mathbf{d}) \rightarrow (\mathbf{c}, \sigma) $$
    where $\mathbf{x}$ is the 3D point, $\mathbf{d}$ is the viewing direction, $\mathbf{c}$ is color, and $\sigma$ is density [S2].
*   **Objects:** Each object class shares a single volumetric prior (a shared MLP) [S1, unofficial]. Objects are represented as augmented implicit neural radiance fields following Mildenhall et al. [S2]. The input to the object network includes the 3D query point augmented with a latent descriptor $l_o$ [S2].

**Algorithm Steps:**
1.  **Graph Construction:** Initialize the graph $S$ with a root node $W$, a camera node $C$, a background node, and dynamic nodes for each object class [S2].
2.  **Learning Representations:** Optimize network weights $\theta$, latent codes $l_o$, and edge transformations by minimizing the loss between rendered images and input video frames using tracking data [S2].
    *   The background network is trained on static parts of the scene [S2].
    *   Object networks are trained on instances of a class, sharing weights but using instance-specific latent codes $l_o$ [S2].
3.  **Assigning Transformations:** For each frame, use tracking data to determine the position and orientation of each object. Assign the corresponding affine transformation $M_{uv}$ to the edges originating from the root $W$ [S2].
4.  **Ray Marching for Rendering:** For a target camera pose and object configuration:
    a.  For each pixel, cast a ray $\mathbf{r}$ from the camera [G].
    b.  Sample points $\mathbf{x}_i$ along the ray with spacing $\delta_i$.
    c.  Query the background network $F_{\theta_{bckg}}(\mathbf{x}_i, \mathbf{d})$ to get background density $\sigma_{bckg}$ and color $\mathbf{c}_{bckg}$ [S2].
    d.  For each object $o$, retrieve the local transformation $T^W_{o}$ by traversing from root $W$ to object node $F_{\theta_o}$ [S2]. Transform $\mathbf{x}_i$ to the object's canonical space $\mathbf{x}_c$ using $T^W_{o}$ and the scaling $S_o$ [S2]. Query the object network $F_{\theta_o}(\mathbf{x}_c, \mathbf{d}, l_o)$ to get object density $\sigma_o$ and color $\mathbf{c}_o$ [S2].
    e.  Composite the colors and densities using standard volume rendering integration [G].
5.  **Optimization:** Minimize the loss between rendered images and input frames by optimizing network weights $\theta$, latent codes $l_o$, and edge transformations [S2].

**Parameters:**
*   **Shared Volumetric Prior:** One network per object class (e.g., one for all cars, one for all buses) [S1, unofficial].
*   **Latent Code:** A vector $l_o$ appended to the input of the object network to distinguish instances [S2].

**Edge Cases and Pitfalls:**
*   **Tracking Data Dependency:** The method requires annotated tracking data for each rigidly moving object [S1, unofficial].
*   **Rigid Motion Assumption:** Objects are assumed to move rigidly; non-rigid deformation is not supported [S1, unofficial].
*   **2.5D Background:** The background is represented as sparse planes, which may limit accuracy for complex static geometry with significant depth variation compared to full 3D volumes [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Rendering time scales with the number of sampled points and the number of active objects intersected by rays [G].
*   **Memory Complexity:** Lower than single-network NeRF for scenes with many similar objects, as object representations are shared [G].
*   **Strengths:** Enables novel view synthesis of dynamic scenes; allows for editing scene composition (rearranging objects); facilitates background-foreground decomposition; supports 3D object detection via inverse rendering [S1, unofficial][S2].
*   **Limitations:** Requires tracking data; limited to rigidly moving objects; background representation is simplified (2.5D) [S1, unofficial][S2].
*   **When to use:** Ego-vehicle view synthesis, automotive perception dataset enrichment, scenes with distinct, independently moving rigid objects [S1, unofficial].
*   **When not to use:** Scenes with non-rigid deformation, scenes without tracking data, or when high-fidelity complex static background geometry is required [S1, unofficial].

## Background
Neural Scene Graphs was introduced by Ommer et al. in 2021 [S2]. It addresses the limitation of existing neural rendering methods that assume static scenes [S2]. The method builds on the implicit neural radiance field representation by Mildenhall et al. [S2]. It is used in applications such as autonomous driving simulation and 3D object detection [S1, unofficial][S3].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] Neural Scene Graphs for Dynamic Scenes, https://doi.org/10.1109/cvpr46437.2021.00288, fetched 2026-10-26
[S3] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
