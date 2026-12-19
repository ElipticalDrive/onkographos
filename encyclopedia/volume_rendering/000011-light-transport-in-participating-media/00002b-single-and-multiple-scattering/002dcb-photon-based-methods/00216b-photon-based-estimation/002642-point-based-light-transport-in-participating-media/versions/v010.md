# Point-Based Light Transport in Participating Media

Also called: Point-Based Global Illumination in Participating Media, Point-Based Global Illumination for Participating Media, Point-Based Light Transport for Participating Media with Refractive Boundaries, PBGI for homogeneous media with refractive boundaries

## Overview
Point-Based Light Transport in Participating Media is a global illumination method for homogeneous translucent materials with refractive boundaries that decorrelates scene complexity from illumination computation by replacing the scene with a shaded point cloud (volume samples) for indirect illumination, while keeping polygonal representation for direct visibility [S1, S3]. It computes single, double, and multiple scattering contributions separately, handling refraction at boundaries which breaks screen-space coherence [S3]. It sets itself apart from its siblings [Compute Shader Photon Integration](2111-compute-shader-photon-integration.md), [Volumetric Photon Mapping](2190-volumetric-photon-mapping.md), and [Photon Beam Storage in BVH](2275-photon-beam-storage-in-bvh.md) by using a precomputed multiple scattering table and a specific tree-cut traversal for double scattering, rather than relying solely on density estimation kernels or beam-based storage for all scattering orders [S1, S3].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Polygonal mesh of the translucent object (with homogeneous material properties: index of refraction $\eta$, scattering coefficient $\sigma_s$, absorption coefficient $\sigma_a$, phase function $p(\hat{i}, \hat{o})$), light source positions, camera ray [S1, S3].
*   **Outputs:** Radiance $L$ for each camera ray sample [S1].

**Data Structures:**
1.  **Light Surface Samples:** Blue-noise distributed points on the object surface (or outer transparent layer) [S1]. Each stores position $\mathbf{x}_s$, diffuse intensity $I_s$, and indirect illumination from inside the material [S1]. Organized in an octree spatial hierarchy [S1].
2.  **Light Volume Samples:** Points inside the medium [S1]. Each stores position $\mathbf{x}_v$, incoming light direction $\mathbf{d}_v$, incoming light intensity $I_v$, and an Oriented Bounding Box (OBB) defining its volume of influence [S1, S3]. Organized in an octree spatial hierarchy [S1]. Each octree node stores average position, average incoming light direction, and combined bounding box of descendants [S1].
3.  **Multiple Scattering Table:** A compressed 4D table $L_o(\rho/\ell, z/\ell, \theta, \phi)$ storing outgoing radiance for an infinite medium [S1]. Stored in cylindrical coordinates $(\rho, z)$ indexed by distances divided by mean-free-path $\ell$, and spherical coordinates $(\theta, \phi)$ for outgoing direction [S1].

**Precomputation Steps:**
1.  **Surface Sampling:** Place blue-noise surface samples on the object surface [S1]. If enclosed in transparent layers, place samples on the outer layer, connect to light, trace refracted ray through layers to the participating media, and remove samples too close to others to ensure minimal distance [S1].
2.  **Volume Sampling:** For each surface sample, connect to the light source, compute the refracted ray inside the material (including internal reflections), and sample this ray to create volume samples [S1].
3.  **Hierarchy Construction:** Build an octree spatial hierarchy over the light volume samples [S1]. Build an octree spatial hierarchy over the light surface samples [S3].
4.  **Multiple Scattering Table Generation:** Simulate photon propagation in an infinite medium with a point light source sending photons in a single direction [S1]. Accumulate results to form a table of material response [S1]. Store response in cylindrical coordinates $(\rho, z)$ indexed by distances divided by mean-free-path [S1]. Store outgoing radiance in spherical coordinates $(\theta, \phi)$ relative to the current frame, creating a 4D table $L_o(\rho/\ell, z/\ell, \theta, \phi)$ [S1].
5.  **Table Compression:** Trace particles in an infinite medium starting from a point light source along the z-axis [S1]. Store contributions in a 2D grid of 512x512 cells using cylindrical coordinates $(\rho, z)$ [S1]. Each cell stores a lobe in spherical coordinates $(\theta, \phi)$ sampled with 18 directions for $\theta$ and 36 for $\phi$ [S1]. Compress using a bottom-up quadtree: replace four neighboring cells with identical lobes with a single cell storing the same lobe [S1].

**Rendering Steps:**
For each camera ray reaching the translucent object:
1.  **Ray Sampling:** Compute the refracted ray inside the object with direction $\mathbf{o}$ [S3]. Place sample points $P_k$ on this ray, defined by depth $d_k$ from the entry point [S3].
    *   If the camera ray reaches the media directly or after specular events, place $k_{max}$ samples with exponential depth distribution [S1].
    *   If it reaches after diffuse interactions, sample randomly with a smaller number of samples (as low as one) [S1].
2.  **Single Scattering Computation:** Traverse the volume sample octree [S1]. Stop traversal if a node's bounding box does not contain $P_k$ [S1]. Continue until leaf nodes. Average contributions from all leaf nodes $v_i$ whose bounding box contains $P_k$ [S1].
3.  **Double Scattering Computation:** Traverse volume sample octree until a tree cut is reached based on a criterion: solid angle sustained by the node from $P_k$ multiplied by the phase function between outgoing direction $\mathbf{o}$ and direction from $P_k$ to node center $v_i$ [S1]. Compute double scattering for each node in the tree cut [S1]. Clamp weak singularities caused by $r_{12}$ [S1].
4.  **Multiple Scattering Computation:** Use the same tree cut as double scattering [S1]. For each node, find cylindrical coordinates $(\rho_k, z_k)$ of $P_k$ around the $(v_i, \mathbf{d}_i)$ axis [S1]. Extract outgoing radiance $L_o$ from the precomputed table using these coordinates and the transformed outgoing direction [S1].
5.  **Bounced Multiple Scattering Computation:** Compute a tree cut over surface samples using the same refinement criterion as double scattering (solid angle * phase function) [S1]. Accumulate contributions from surface samples by multiplying stored incoming diffuse radiance with surface BRDF $f_r$ [S1].
6.  **Final Radiance:** Sum all contributions from all sample points $P_k$ along the camera ray [S1].

**Formulas:**
*   **Transmittance:** $Tr(\mathbf{x} \leftrightarrow \mathbf{x}_t) = e^{-\sigma_t \|\mathbf{x} - \mathbf{x}_t\|}$ [S1].
*   **Mean-free-path:** $1/\ell = \sigma_t = \sigma_s + \sigma_a$ [S1].
*   **Camera Ray Sample Depth:** $d_k = -\frac{1}{\sigma_t} \log\left(1 - \frac{k(1 - e^{-\sigma_t d_{max}})}{k_{max}}\right)$, where $d_{max}$ is the exit point depth, $k$ is the sample index (1 to $k_{max}$) [S1].
*   **Single Scattering at $P_k$:**
    $$ single(P_k) = e^{-\sigma_t d_k} \frac{1}{N_v} \sum_{i} \sigma_s p(\mathbf{o}, \mathbf{d}_{vi}) I_{vi} $$
    where $N_v$ is number of leaf nodes whose bounding box contains $P_k$, $\mathbf{d}_{vi}$ is incoming light direction of volume sample $i$, and $I_{vi}$ is incoming light intensity [S1].
*   **Double Scattering at $P_k$:**
    $$ double(P_k) = e^{-\sigma_t d_k} \sum_{i} \frac{e^{-\sigma_t r_i} I_{vi}}{r_i^2} \sigma_s^2 p(\mathbf{o}, \mathbf{m}_i) p(\mathbf{m}_i, \mathbf{d}_{vi}) $$
    where $r_i = \|P_k - v_i\|$, $\mathbf{m}_i = (P_k - v_i)/\|P_k - v_i\|$ [S1].
*   **Multiple Scattering at $P_k$:**
    $$ mult(P_k) = e^{-\sigma_t d_k} \sum_{i} \frac{L_o\left(\frac{\rho_k}{\ell}, \frac{z_k}{\ell}, T_{(v_i, \mathbf{d}_i)}(\mathbf{o})\right)}{v_i} $$
    where $z_k = (P_k - v_i) \cdot \mathbf{d}_i$, $\rho_k = \|(P_k - v_i) - z_k \mathbf{d}_i\|$, $\ell$ is mean-free-path, $L_o$ is outgoing radiance from precomputed table, $T_{(v_i, \mathbf{d}_i)}(\mathbf{o})$ is direction $\mathbf{o}$ in the frame defined by $(v_i, \mathbf{d}_i)$ [S1].
*   **Bounced Multiple Scattering at $P_k$:**
    $$ bounced(P_k) = e^{-\sigma_t d_k} \sum_{j} \frac{e^{-\sigma_t q_j} I_{sj}}{q_j^2} f_r(\mathbf{t}_j) \sigma_s p(\mathbf{o}, \mathbf{t}_j) $$
    where $q_j = \|P_k - s_j\|$, $\mathbf{t}_j = (P_k - s_j)/\|P_k - s_j\|$, $s_j$ is surface sample, $I_{sj}$ is stored incoming diffuse radiance, $f_r$ is surface BRDF [S1].
*   **Total Radiance:**
    $$ L = \sum_k (single(P_k) + double(P_k) + mult(P_k) + bounced(P_k)) $$
    Sum of all contributions from all sample points $P_k$ along the camera ray [S1].

**Parameters:**
*   **Grid Resolution:** The precomputed multiple scattering table discretizes cylindrical coordinates into a 2D grid of 512 × 512 cells [S1].
*   **Angular Sampling:** The lobes in the precomputed table are sampled with 18 directions for $\theta$ and 36 for $\phi$ [S1].
*   **Compression Result:** Memory cost reduced from 8.4 GB to approximately 100 MB [S1].
*   **k_max:** Maximum number of sample points on a camera ray. Typical values depend on scene complexity and desired quality [S1].

**Edge Cases and Pitfalls:**
*   **Weak Singularities:** Weak singularities caused by $r_{12}$ in double scattering are handled by clamping [S1].
*   **Homogeneity:** Assumes homogeneous materials; extension to heterogeneous materials with spatially varying scattering properties requires further work [S2].
*   **Refraction Limits:** The algorithm cannot handle multiple refractions caused by concave geometries; it only handles light paths with a single refraction on the camera ray and a single refraction on the light ray [S3].
*   **Visibility:** Does not consider visibility when summing contributions from volume and surface samples to a camera sample, resulting in over-estimation when there is occlusion [S2].
*   **Bias:** Point based methods are biased [S2].

## Subtopics

### [Covariance Driven Single Scattering Computation](12280-covariance-driven-single-scattering-computation.md)
This method extends point-based light transport for participating media with refractive boundaries by replacing fixed kernel sizes with dynamic kernels predicted by the local light field's frequency content. It solves the problem of over-blurred single scattering in high-frequency volume caustics by using the determinant of a covariance matrix to adaptively shrink the sampling kernel where light transport is complex, allowing fewer samples to capture sharp details. It sets itself apart from its parent method [Point-Based Light Transport in Participating Media](3763-point-based-light-transport-in-participating-media.md) by specifically optimizing the single scattering pass with frequency analysis, while retaining the parent's approach for double and multiple scattering.

## Operating characteristics
*   **Time Complexity:** Up to 60x faster than UPBP [S1]. Speed-ups from 9x to 60x depending on scene complexity [S1]. Rendering time: 41 minutes for the example scene (olive oil) using the proposed method, compared to 6 hours for the UPBP reference [S1]. The GPU implementation yields 30 fps when moving the viewpoint and 25 fps when editing the light position or material parameters [S3].
*   **Memory Complexity:** Memory footprint is much smaller than UPBP [S1]. The precomputed table compression reduces memory cost from 8.4 GB to approximately 100 MB [S1].
*   **Strengths:** Fast convergence with little noise. Natural compromise between computation time and quality [S1]. Handles curved surfaces and triangles with interpolated normals. Supports edition of material properties and light position. Targets a large range of translucent materials from almost transparent to almost opaque [S1, S3].
*   **Limitations:** Assumes homogeneous materials. Does not consider visibility, leading to over-estimation with occlusion. Biased. Cannot handle multiple refractions caused by concave geometries [S1, S2, S3].
*   **When to use:** Translucent materials with low albedo and large mean-free-path, where low-order scattering effects dominate. Suitable for rendering applications needing limited rendering cost and interactive rendering applications, e.g., interactive media editing and lighting editing [S1, S2].
*   **When not to use:** Heterogeneous materials, scenes with complex concave refractive boundaries causing multiple refractions, or when unbiased results are required [S2, S3].

## Background
Origin: Introduced by Beibei Wang, Jean-Dominique Gascuel, and Nicolas Holzschuch from INRIA and Université Grenoble-Alpes in 2016 [S1]. The method was presented at the Eurographics Symposium on Rendering [S1]. It builds on the Point-Based Global Illumination framework [S1].

## Sources
[S1] Point-Based Light Transport for Participating Media with Refractive Boundaries, https://doi.org/10.2312/sre20161216, fetched 2026-10-26
[S2] A survey on rendering homogeneous participating media, https://doi.org/10.1007/s41095-021-0249-1, fetched 2026-10-26
[S3] Point-Based Rendering for Homogeneous Participating Media with Refractive Boundaries, https://doi.org/10.1109/TVCG.2017.2768525, fetched 2026-10-26
