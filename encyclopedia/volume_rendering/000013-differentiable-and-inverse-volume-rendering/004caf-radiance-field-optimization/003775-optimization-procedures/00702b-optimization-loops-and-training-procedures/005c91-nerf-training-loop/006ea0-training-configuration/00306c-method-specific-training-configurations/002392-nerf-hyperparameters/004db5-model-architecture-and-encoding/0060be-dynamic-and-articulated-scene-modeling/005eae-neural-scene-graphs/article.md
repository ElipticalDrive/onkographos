# Neural Scene Graphs
## Overview
Neural Scene Graphs (NSG) is a method for novel view synthesis from monocular videos that decomposes a dynamic scene with multiple independent rigidly moving objects into a learned scene graph encoding individual object transformations and radiances [S1, unofficial][S2]. It sets itself apart from standard NeRF approaches by using a hierarchical graph structure with object-level implicit representations, allowing for the rendering of unseen object arrangements and background-foreground decomposition [S2].

## How it works
**Inputs and Outputs:**
* **Inputs:** A sequence of monocular video frames (ego-vehicle views) and annotated tracking data for rigidly moving objects [S1, unofficial][S2].
* **Outputs:** A rendered novel view of the scene, or a decomposed representation of static background and dynamic objects [S1, unofficial][S2].

**Data Structures:**
The scene is defined as a directed acyclic graph $S$ [S2]:
$$ S = \langle W, C, F, L, E \rangle $$
* $W$: The root node representing the global world space [S2].
* $C$: The camera node [S2].
* $F$: The set of representation nodes (neural networks) for the background and objects [S2].
* $L$: The set of latent descriptors for objects [S2].
* $E$: The set of edges representing transformations or property assignments [S2].

**Edges:**
Edges $E$ represent affine transformations from node $u$ to $v$ or property assignments [S2]:
$$ E = \{ e_{u,v} \in \{ [\mathbf{I}], M_{uv} \} \} $$
where $M_{uv}$ is a $4 \times 4$ affine transformation matrix:
$$ M_{uv} = \begin{bmatrix} R & t \\ 0 & 1 \end{bmatrix}, \quad R \in \mathbb{R}^{3 \times 3}, t \in \mathbb{R}^3 $$
$[\mathbf{I}]$ denotes the identity transformation [S2].

**Representation Models:**
* **Background:** A single background representation model $F_{\theta_{bckg}}$ approximates static parts. It is a neural radiance field living on sparse planes (parallel to the image plane) rather than a volume, providing a 2.5D representation [S1, unofficial][S2].
$$ F_{\theta_{bckg}}: (x, d) \rightarrow (c, \sigma) $$
where $x$ is the 3D point, $d$ is the viewing direction, $c$ is color, and $\sigma$ is density [S2].
* **Objects:** Scene objects are represented as augmented implicit neural radiance fields, following Mildenhall et al. [S2]. Instances of the same object class share a single volumetric prior (a shared network $F_\theta$) [S1, unofficial][S2].
* **Scaling:** To handle different scales of the same object type, a non-uniform scaling matrix $S_o$ is assigned at the edge $e_{o,f}$ between an object node and its shared representation model $F$ [S2].
* **Latent Codes:** Similar objects are modeled using the same network by adding a latent vector $z$ (or $l_o$) to the input 3D query point [S2].

**Algorithm Steps:**
1. **Graph Construction:** Initialize the scene graph with a root node $W$, a camera node $C$, a background node, and dynamic nodes for each tracked object [S2].
2. **Edge Assignment:**
   * For edges originating from the root $W$, assign transformations $T^W_v$ between the global world space and the local object or camera space [S2].
   * For edges between an object node and its shared representation model, assign the non-uniform scaling $S_o$ [S2].
3. **Transformation Traversal:** To retrieve an object's local transformation and position $p_o = [x, z, y]_o$, traverse the graph from the root node $W$, applying transformations along the edges until the desired object node $F_{\theta_o}$ is reached [S2]. This ends in the frame of reference defined by the accumulated transformations [S2].
4. **Rendering:**
   * Cast rays from the camera node $C$ [G].
   * For each ray, determine intersections with the background planes and object bounding volumes [G].
   * Query the background network $F_{\theta_{bckg}}$ for static parts [G].
   * Query the object networks $F_{\theta_o}$ (using the transformed coordinates and latent codes) for dynamic parts [G].
   * Composite the colors and densities along the ray using standard volume rendering integration [G].

**Parameters:**
* **Shared Volumetric Prior:** Each object class (e.g., car, bus) shares a single network [S1, unofficial].
* **Encoding:** Fourier encodings are used to aid learning high-frequency functions in the MLP models [S2].

**Edge Cases and Pitfalls:**
* **Tracking Data Dependency:** The method requires annotated tracking data for each rigidly moving object over the input frames [S1, unofficial]. Lack of tracking data prevents the decomposition of dynamic objects [S1, unofficial][S2].
* **Rigid Motion Assumption:** The method assumes objects are rigidly moving [S1, unofficial]. Non-rigid deformations are not explicitly modeled in the core graph structure described [S1, unofficial][S2].

## Subtopics

### MoCo-NeRF
Uses momentum contrast for dynamic scenes. [MoCo-NeRF](16197-moco-nerf.md) [G]

### A-NeRF
Articulated NeRF for human avatars. [A-NeRF](18108-a-nerf.md) [G]

### Pixel-aligned Volumetric Avatars (PVA)
Pixel-aligned representations for dynamic humans. [PVA](18139-pixel-aligned-volumetric-avatars-pva.md) [G]

### SelfNeRF
Self-supervised learning for dynamic scenes. [SelfNeRF](18160-selfnerf.md) [G]

### CLA-NeRF
Camera and Light Adaptation for NeRF. [CLA-NeRF](20285-cla-nerf.md) [G]

### Object-Centric Voxelization for Dynamic Scenes
Voxel-based object-centric representation. [Object-Centric Voxelization](20318-object-centric-voxelization-for-dynamic-scenes.md) [G]

### MI-NeRF
Mutual Information for dynamic NeRF. [MI-NeRF](21740-mi-nerf.md) [G]

## Operating characteristics
* **Time and Memory Complexity:** Not given in the sources [G].
* **Measured Performance:** Not given in the sources [G].
* **Scaling:** Not given in the sources [G].
* **Strengths:** Enables novel view synthesis of dynamic scenes; allows rendering of unseen object arrangements; facilitates background-foreground decomposition; supports 3D object detection via inverse rendering [S2, S3].
* **Limitations:** Requires annotated tracking data; assumes rigid object motion; limited to scenes with independently moving rigid objects [S1, unofficial][S2].
* **When to use:** When novel view synthesis and scene decomposition (background/foreground) are required for dynamic scenes with tracked rigid objects, particularly in automotive contexts [S1, unofficial].
* **When not to use:** For static scenes (standard NeRF is simpler), for non-rigid deformations, or when tracking data is unavailable [S1, unofficial][S2].

## Background
Neural Scene Graphs was introduced by Ommer et al. in 2021 [S1, unofficial][S2]. It was developed to address the limitation of existing neural rendering methods that encode the entire scene into a single, static network, which cannot handle dynamic scenes or allow for independent manipulation of objects [S2]. The method builds on the implicit neural radiance field representation by Mildenhall et al. [S2]. Applications include enriching training datasets for automotive perception and improving object detection and scene understanding [S1, unofficial].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] Neural Scene Graphs for Dynamic Scenes, https://doi.org/10.1109/cvpr46437.2021.00288, fetched 2026-10-26
[S3] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
