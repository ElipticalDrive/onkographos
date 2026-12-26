# VCP Octree Construction
Also called: Bottom-up VCP Octree, Dynamic Memory Management, Hierarchical Subvolume Rendering, Hierarchical VCP Octree, Subvolume Loading

## Overview
This method constructs a hierarchical octree structure from a Vector-to-Closest-Point (VCP) grid to store VCP information only in the close vicinity of the surface, thereby lowering memory requirements while ensuring no intersection is lost during ray-casting [S1, unofficial]. It sets itself apart from flat VCP grid implementations by using a bottom-up merging strategy to eliminate empty space and by dynamically loading refined subvolumes into GPU memory based on camera proximity, enabling significantly finer resolution with reduced runtime memory traffic [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A VCP grid containing scalar distances for empty blocks and VCP vectors for non-empty blocks, along with a scene bounding box [S1, unofficial].
- Output: A hierarchical octree structure where non-empty leaves are encoded as negative integers, and leaf data is stored in a compact 3D texture [S1, unofficial].

**Data Structures:**
1. **Octree Nodes:** Non-empty leaves are stored as negative integers `-(leafIdx + 1)`, where `leafIdx` points to the index in the VCP leaf data structure [S1, unofficial]. The exact encoding for internal and empty nodes is not specified in the sources [G].
2. **VCP Leaf Data:** A 3D texture storing compressed VCP vectors [S1, unofficial]. Each non-empty leaf stores $2^3 = 8$ VCP vectors [S1, unofficial]. Adjacent leaves sharing grid points share 4 VCP vectors to reduce memory usage [S1, unofficial]. Vectors are stored in spherical coordinates $(r, \theta, \phi)$ packed into 32 bits: radius $r$ uses 13 bits, azimuthal angle $\theta$ uses 9 bits, and polar angle $\phi$ uses 10 bits [S1, unofficial].

**Algorithm Steps:**
1. Divide the scene bounding box into subvolumes [S1, unofficial]. Construct a VCP hierarchy for each subvolume by restricting the VCP grid to that region [S1, unofficial].
2. For each block, compute the minimum distance $d_{\min}$ [S1, unofficial]. If the block is empty, $d_{\min}$ is the minimum of all scalar per-vertex distances [S1, unofficial]. If the block is non-empty, $d_{\min}$ is the minimum of all VCP distances of the vertices of the non-empty blocks [S1, unofficial].
3. Set threshold $t = 2 \times d_{\text{diag}}$, where $d_{\text{diag}}$ is the distance between two diagonally neighboring grid points at the finest resolution [S1, unofficial]. Mark blocks with $d_{\min} > t$ as empty [S1, unofficial].
4. Construct the octree bottom-up by merging groups of $2^3$ blocks [S1, unofficial]. The exact merge rules beyond empty/non-empty classification are not provided in the sources [G].
5. Compress leaf data by transforming each VCP vector $\vec{v}$ to spherical coordinates $(r, \theta, \phi)$ with $\theta \in [-\pi/2, \pi/2]$ and $\phi \in [0, 2\pi]$ [S1, unofficial]. Compute radius $r_{\text{raw}} = \|\vec{v}\| / r_{\text{max}}$, clamp to $r = \min(r_{\text{raw}}, 1)$, and apply $r \leftarrow \sqrt{r}$ for small-radius precision [S1, unofficial]. Pack $r, \theta, \phi$ into 32 bits as described [S1, unofficial].
6. Sort leaves by octree level, then by xyz-order (x-axis greatest length) to allow adjacent blocks to share 4 VCP vectors [S1, unofficial]. Store sorted leaves in a 3D texture [S1, unofficial].
7. Load subvolumes in the background using DirectX 11 multithreading [S1, unofficial]. During ray-casting, if the distance to the camera is less than a threshold of $1/4$ of the object's bounding box diameter, perform a lookup in the refined structure [S1, unofficial].

**Formulas:**
- Threshold: $t = 2 \times d_{\text{diag}}$ [S1, unofficial].
- Normalized radius: $r = \min(\|\vec{v}\| / r_{\text{max}}, 1)$ [S1, unofficial].
- Precision scaling: $r \leftarrow \sqrt{r}$ [S1, unofficial].

**Parameters:**
- $t$: Threshold for marking blocks as empty. Set to $2 \times d_{\text{diag}}$ [S1, unofficial].
- Subvolume threshold: Distance to camera for loading refined subvolumes. Set to $1/4$ of the object's bounding box diameter [S1, unofficial].

**Edge Cases and Pitfalls:**
- Rendering artifacts occur if planes substitute triangles because triangle boundaries are lost [S1, unofficial]. This is avoided by combining the method with trilinear interpolation, returning the VCP with the greater length as the final result [S1, unofficial].
- Popping artifacts may occur when switching to different subvolume levels, but are considered acceptable due to reduced runtime memory requirements enabling finer resolution [S1, unofficial].

## Subtopics

### [GPU Octree Encoding](10089-gpu-octree-encoding.md)
This method defines the memory layout and traversal optimization for the implicit octree used in VCP surface ray-casting. It encodes the octree hierarchy into a compact array of 32-bit signed integers to eliminate explicit pointer indirections on the GPU. It differs from standard octrees by packing internal node children, empty leaf distances, and non-empty leaf indices into a single signed integer per node. Choose it when GPU memory bandwidth is a bottleneck and pointer chasing must be avoided.

### VCP Leaf Data Compression
This variant details the memory layout and compression scheme for the leaf data structure [S1, unofficial]. It transforms VCP vectors to spherical coordinates $(r, \theta, \phi)$ and packs them into 32 bits: 13 bits for radius, 9 bits for azimuthal angle, and 10 bits for polar angle [S1, unofficial]. It sorts leaves by octree level and xyz-order (x-axis greatest length) to allow adjacent blocks to share 4 VCP vectors, storing them in a 3D texture [S1, unofficial]. Choose it when minimizing per-vector memory footprint and enabling spatial sharing across adjacent blocks is required.

## Operating characteristics
- **Time Complexity:** Construction requires a bottom-up pass over the grid to compute distances and merge blocks [G]. Dynamic loading runs in the background without interrupting the rendering loop [S1, unofficial].
- **Memory Complexity:** Significantly reduced compared to flat VCP grids by storing data only near the surface [S1, unofficial]. Leaf compression reduces storage to 32 bits per vector [S1, unofficial].
- **Performance:** Enables finer resolution rendering on GPUs with limited memory [S1, unofficial]. Dynamic loading provides adaptive refinement based on camera proximity [S1, unofficial].
- **Strengths:** Low memory footprint, preserves intersections, and supports adaptive refinement [S1, unofficial].
- **Limitations:** Potential popping artifacts during subvolume switching and implementation complexity for dynamic loading and custom data packing [S1, unofficial].

## Background
The VCP Octree Construction method was introduced in the paper "Vector-to-Closest-Point Octree for Surface Ray-Casting" [S1, unofficial]. It builds upon the VCP surface representation, which stores a vector field where each grid point stores a vector to the closest point on the original geometry [S1, unofficial]. The octree structure was developed to address the high memory requirements of storing VCP data for large scenes, enabling efficient surface ray-casting on GPUs [S1, unofficial].

## Sources
[S1] Vector-to-Closest-Point Octree for Surface Ray-Casting, https://doi.org/10.2312/vmv.20151259, fetched 2026-10-26 (unofficial)
