# Voxel Cone Tracing

Also called: Cone Tracing Algorithm, Glossy Reflections via Cone Tracing, Real-time Indirect Illumination Algorithm, Two-Bounce Indirect Illumination, Voxel Cone Tracing Pipeline, Voxel Cone Tracing for Radiance

## Overview
Voxel Cone Tracing (VCT) is a real-time global illumination technique that approximates indirect lighting by voxelizing the scene geometry into a hierarchical 3D texture (or sparse octree) and sampling it via cone tracing [S2][S3, S35, unofficial]. It solves the problem of computing two-bounce indirect illumination (diffuse inter-reflections and glossy reflections) for dynamic scenes at interactive framerates, where traditional ray tracing is too expensive and screen-space methods lack off-screen information [S2][S35, unofficial]. What sets it apart from its siblings, such as [Froxel-based Volumetric Rendering](1919-froxel-based-volumetric-rendering.md) which focuses on volumetric fog, and [Deferred Voxel Shading](4685-deferred-voxel-shading.md) which uses voxelized shading rates, is its specific use of expanding cones to integrate incoming radiance over a solid angle, naturally anti-aliasing the result and supporting glossy materials via aperture adaptation [S2][S4, S39, unofficial].

## How it works
The method consists of three primary phases: Voxelization and Light Injection, Mipmap Filtering, and Cone Tracing (Light Gathering) [S2][S35, unofficial].

### Inputs and Outputs
*   **Inputs:** Scene geometry (triangle meshes), material properties (albedo, normal, roughness), light sources (position, color, intensity), and camera parameters [S2][S35, unofficial].
*   **Outputs:** Final pixel color containing direct illumination, ambient occlusion, indirect diffuse lighting, and indirect specular/glossy reflections [S2][S35, unofficial].

### Data Structures
The core data structure is a hierarchical representation of the scene's outgoing radiance and occlusion [S2][S8, unofficial].
1.  **Dense 3D Texture (Voxel Grid):** A mip-mapped 3D texture (e.g., `GL_RGBA8` or `RGBA16`) where each voxel stores color (RGB) and opacity/occlusion (A) [S1, S11, S36, unofficial]. The base level stores direct illumination [S40, unofficial]. Higher MIP levels store pre-filtered, lower-resolution averages of the scene [S40, unofficial].
2.  **Sparse Voxel Octree (SVO):** An alternative to the dense grid, storing only occupied voxels in a tree structure to save memory [S2][S8, unofficial]. Nodes are often grouped into tiles [S41, unofficial].
3.  **Light View Map:** A 2D texture or buffer storing world-space positions and normals of surface fragments visible from light sources, used to inject radiance into the voxel structure [S2][S34, unofficial].

### Numbered Steps

#### Phase 1: Voxelization and Light Injection
1.  **Voxelization:** Render the scene geometry into the base level of the voxel grid [S25, S35, unofficial]. This is typically done by disabling depth testing and face culling, and projecting triangles along their dominant normal axis to prevent cracks [S35, S42, unofficial]. Conservative rasterization or atomic operations are used to accumulate light contributions into voxels [S42, unofficial].
2.  **Light Injection:** For each light source, render the scene from the light's perspective to generate a "Light View Map" [S2][S34, unofficial]. Splat photons (radiance and direction) from visible fragments into the leaves of the voxel grid (base MIP level) [S2, S31]. This captures direct illumination and the first bounce of light [S40, unofficial].

#### Phase 2: Mipmap Filtering
3.  **Filtering:** Generate MIP levels for the voxel grid [S40, S41, unofficial]. Each higher MIP level is computed by filtering the lower level, effectively averaging the radiance over a larger volume [S40, unofficial].
    *   For isotropic grids, a simple box or Gaussian filter is applied [S30, unofficial].
    *   For SVOs or anisotropic variants, the filtering may preserve directional information (e.g., Gaussian lobes) to maintain glossiness [S2][S41, unofficial].
    *   This step pre-integrates the scene geometry, allowing cone tracing to sample larger areas at distance without missing details [S40, unofficial].

#### Phase 3: Cone Tracing (Light Gathering)
For each visible fragment in the final rendering pass, compute indirect illumination by tracing cones into the voxel grid [S2].

4.  **Initialize Accumulators:**
    *   Set accumulated radiance $L_v \leftarrow [0, 0, 0, 0]$ (RGBA) [S5, S40, unofficial].
    *   Set accumulated opacity $\alpha \leftarrow 0$ [S31].
    *   Set current distance $t \leftarrow \text{voxel\_offset}$ (a small value to skip the surface's own voxel and avoid self-intersection) [S5, S40, unofficial].

5.  **Marching Loop:** While $t < \text{max\_dist}$ and $\alpha < 1.0$:
    a.  **Calculate Cone Diameter:** Compute the diameter $d$ of the cone at the current distance $t$ based on the aperture angle $\gamma$ (or roughness for specular):
        $$ d = 2 \cdot t \cdot \tan\left(\frac{\gamma}{2}\right) $$
        [S3, S35, unofficial]. For specular cones, $\gamma$ is derived from the material's roughness [S2][S14, unofficial].
    b.  **Determine MIP Level:** Calculate the Level of Detail (LOD) for sampling:
        $$ \text{lod} = \log_2\left(\frac{d}{\text{voxel\_size}}\right) $$
        Clamp $\text{lod}$ to a minimum of 0 [S13, S35, unofficial].
    c.  **Sample Position:** Compute the 3D texture coordinate:
        $$ \text{pos} = \text{origin} + t \cdot \text{direction} $$
        [S13, S40, unofficial].
    d.  **Voxel Sample:** Retrieve color $c_{step}$ and opacity $\alpha_{step}$ from the voxel grid at `pos` and `lod` using trilinear or quadrilinear interpolation [S4, S26, unofficial].
        *   If using a Sparse Voxel Octree, traverse the tree to find the leaf node [S26, unofficial].
        *   If using a Dense Texture, use hardware texture sampling with the calculated LOD [S13, unofficial].
    e.  **Front-to-Back Accumulation:** Update the accumulated radiance and opacity using the emission-absorption optical model [S26, unofficial][S31]:
        $$ L_v \leftarrow \alpha \cdot L_v + (1 - \alpha) \cdot \alpha_{step} \cdot c_{step} $$
        $$ \alpha \leftarrow \alpha + (1 - \alpha) \cdot \alpha_{step} $$
        [S26, unofficial][S31].
    f.  **Advance Distance:** Increment $t$ by a step size proportional to the cone diameter:
        $$ t \leftarrow t + \beta \cdot d $$
        where $\beta$ is a constant (often 1.0 or slightly less to ensure overlap) [S3, unofficial][S31].

6.  **Finalize:** Return $L_v$ as the indirect radiance contribution for the cone [S5, unofficial].

7.  **Combine with Direct Lighting:** The final fragment color is computed by combining direct lighting (from shadow maps) and the accumulated indirect lighting from multiple cones [S3, S35, unofficial].
    *   **Diffuse:** Trace $N$ wide-aperture cones (e.g., 6) uniformly distributed over the hemisphere oriented by the surface normal [S3, S37, unofficial].
    *   **Specular:** Trace 1 narrow cone in the reflection direction $\vec{R}$, with an aperture determined by the material's roughness [S2][S39, unofficial].
    *   **Occlusion:** Trace cones towards light sources to compute soft shadows [S6, S35, unofficial].

### Formulas
*   **Cone Diameter:** $d = 2t \tan(\gamma/2)$ [S3, S35, unofficial].
*   **MIP Level:** $\text{lod} = \log_2(d / \text{voxel\_size})$ [S35, unofficial].
*   **Accumulation:** $c_{new} = \alpha_{old} c_{old} + (1 - \alpha_{old}) \alpha_{step} c_{step}$ and $\alpha_{new} = \alpha_{old} + (1 - \alpha_{old}) \alpha_{step}$ [S26, unofficial][S31].
*   **Final Indirect Radiance (Diffuse):** $L_o(x, \hat{\omega}_o) \approx k_d \sum_{j=1}^{N} \hat{W}_j L_v(x, \hat{\omega}_j, \alpha_j)$, where $\hat{W}_j$ is the normalized weight of cone $j$ [S5, unofficial].

### Parameters
*   **Max Distance:** Limits the cone trace length to save performance and avoid sampling distant, irrelevant geometry [S1, S13, unofficial].
*   **Aperture Angle ($\gamma$):** Controls the spread of the cone. For diffuse, typically $\pi/3$ or uniform hemisphere distribution [S34, S37, unofficial]. For specular, derived from roughness [S14, unofficial].
*   **Voxel Size:** Resolution of the base voxel grid [S13, S15, unofficial].
*   **Step Multiplier ($\beta$):** Controls the density of samples along the cone axis [S3, unofficial].

### Edge Cases and Pitfalls
*   **Self-Intersection:** If the cone starts exactly at the surface, it samples its own voxel, causing incorrect self-illumination. An offset is required [S5, S42, unofficial].
*   **Artifacts at Voxel Edges:** Discrete voxel boundaries can cause "staircase" artifacts or darkening [S1, S35, unofficial].
*   **Memory Usage:** Dense 3D textures consume significant VRAM ($4 \times \text{Resolution}^3$ bytes) [S36, unofficial]. Sparse Octrees reduce this but add traversal complexity [S2][S36, unofficial].
*   **Dynamic Scenes:** Voxelization must be updated every frame for dynamic objects, which is computationally expensive [S2][S35, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_cone_trace(origin, direction, aperture_angle, max_dist, voxel_grid, voxel_size, max_mip):
    """
    Performs a single cone trace through a mip-mapped 3D voxel grid.
    
    Args:
        origin: vec3, starting position of the cone.
        direction: vec3, normalized direction of the cone.
        aperture_angle: float, half-angle of the cone in radians.
        max_dist: float, maximum distance to trace.
        voxel_grid: 3D texture, the pre-filtered voxel representation.
        voxel_size: float, size of a voxel at MIP level 0.
        max_mip: int, maximum valid MIP level index for the texture.
        
    Returns:
        vec4, accumulated radiance (RGB) and opacity (A).
    """
    # Initialize accumulators
    acc_color = vec4(0.0, 0.0, 0.0, 0.0)
    acc_alpha = 0.0
    
    # Offset to avoid self-intersection
    dist = voxel_size * 2.0 
    
    while dist < max_dist and acc_alpha < 1.0:
        # 1. Calculate cone diameter at current distance
        # d = 2 * t * tan(gamma / 2)
        diameter = 2.0 * dist * tan(aperture_angle / 2.0)
        
        # Clamp diameter to minimum voxel size to prevent sampling below base resolution
        diameter = max(diameter, voxel_size)
        
        # 2. Determine MIP level
        # lod = log2(diameter / voxel_size)
        lod = log2(diameter / voxel_size)
        
        # Clamp LOD to valid range [0, max_mip]
        lod = clamp(lod, 0.0, float(max_mip))
        
        # 3. Compute sample position
        sample_pos = origin + direction * dist
        
        # 4. Sample voxel grid
        # Use trilinear/quadrilinear interpolation
        sample = voxel_grid.sample_level(lod, sample_pos)
        
        # sample is vec4(RGB, A)
        sample_color = sample.rgb
        sample_alpha = sample.a
        
        # 5. Front-to-back accumulation
        # c_new = alpha_old * c_old + (1 - alpha_old) * alpha_sample * c_sample
        # alpha_new = alpha_old + (1 - alpha_old) * alpha_sample
        
        weight = 1.0 - acc_alpha
        acc_color = acc_alpha * acc_color + weight * sample_alpha * sample_color
        acc_alpha = acc_alpha + weight * sample_alpha
        
        # 6. Advance distance
        # Step size is proportional to diameter
        dist += diameter 
        
    return acc_color
```

## Subtopics

### [Customized Cone Tracing](3447-customized-cone-tracing.md)
Modifies standard cone behaviors to fix dark corners and unrealistic specular highlights.

### [Cone Traced Reflections](3507-cone-traced-reflections.md)
Uses narrower cones for smooth surfaces and wider cones for rough surfaces to approximate specular GI.

### [Alpha Accumulation for Voxel Cone Tracing](3514-alpha-accumulation-for-voxel-cone-tracing.md)
A front-to-back blending method to handle transparency and prevent black staircase artifacts.

### [Voxel Shading via Convolution](4778-voxel-shading-via-convolution.md)
Models statistical distributions of normals and view directions as Gaussian lobes for analytical BRDF convolution.

### [Voxel Cone Tracing Global Illumination](6037-voxel-cone-tracing-global-illumination.md)
A specific implementation using plain 3D textures for moving cameras, supporting specular and glossy reflections.

### [Anisotropic Voxel Representation and Filtering](11895-anisotropic-voxel-representation-and-filtering.md)
Stores directional pre-integration values to preserve directional visibility during mipmap generation.

### [Online Indirect Illumination via Importance Sampling](15343-online-indirect-illumination-via-importance-sampling.md)
Replaces offline radiance capture with online importance sampling for dynamic lighting scenarios.

### Temporal Multibounce
Achieves multiple light bounces by using information from previous frames during the voxelization stage to approximate indirect lighting [S35, unofficial]. It modifies only the base mipmap level for new data, using higher levels for indirect lighting from the previous stage [S35, unofficial]. An attenuation factor is added to ensure convergence [S35, unofficial].

### Self-Occlusion Avoidance via Offset
Prevents a surface from sampling its own voxel contribution by offsetting the ray origin [S42, unofficial]. If the offset is too small, self-intersection occurs; if too large, close-by surfaces lose GI connectivity [S42, unofficial]. Anisotropic voxels could solve this but require more memory [S42, unofficial].

### AHD Cone Tracing
Utilizes cone tracing restricted to a single direction for static geometry using AHD encoding, resulting in soft shadows cast on static geometry by dynamic objects approximated by spheres [S8, unofficial]. Ambient occlusion is computed analytically, while directional occlusion uses a single cone intersected with sphere representations [S8, unofficial].

### Edge Detection and Selective Re-tracing
Performs an edge detection pass using the depth buffer to identify pixels at the edge of geometry, then re-performs cone tracing at full resolution for those pixels [S41, unofficial]. This improves quality but causes a significant drop in frame rate [S41, unofficial].

### Edge Blurring
An alternative to re-tracing where edge pixels are blurred by averaging with neighbor pixels [S41, unofficial]. This is faster than re-computing cone tracing but yields lower quality [S41, unofficial].

## Operating characteristics
*   **Time Complexity:** The voxelization phase is $O(N)$ with respect to the number of triangles, dominated by rasterization into the 3D texture [S2][S35, unofficial]. The cone tracing phase is $O(C \cdot S)$, where $C$ is the number of cones per fragment (typically 6-7) and $S$ is the number of samples per cone. $S$ depends on the max distance and cone aperture [S2][S35, unofficial].
*   **Memory Complexity:** For a dense 3D texture, memory usage is $O(V^3)$, where $V$ is the voxel resolution [S36, unofficial]. This is high, often requiring significant VRAM [S36, unofficial]. Sparse Voxel Octrees reduce this to $O(N_{voxels})$, but increase traversal cost [S2][S36, unofficial].
*   **Measured Performance:** On hardware like the GTX 480, VCT achieved 25-70 fps for indirect illumination in complex scenes [S2].
*   **Strengths:** Real-time performance, supports dynamic scenes, naturally anti-aliased, supports glossy reflections, no precomputation required for dynamic objects [S2][S4, unofficial].
*   **Limitations:** High memory usage for dense grids, artifacts at voxel boundaries, limited to two-bounce approximation, performance degrades with high voxel resolutions or large max distances [S2][S35, S42, unofficial].
*   **When to Use:** Real-time applications requiring dynamic global illumination, such as games or simulators, where screen-space methods fail or precomputed methods are too static [S2][S35, unofficial].
*   **When Not to Use:** Scenes with extreme static geometry where precomputed radiance transfer is more efficient, or hardware with very limited VRAM [S2][S35, unofficial].

## Background
Voxel Cone Tracing was introduced by Cyril Crassin, Fabrice Neyret, Miguel Sainz, Simon Green, and Elmar Eisemann in 2011 in the paper "Interactive Indirect Illumination Using Voxel Cone Tracing" [S2]. It was presented at SIGGRAPH 2011 by Epic Games researchers and later expanded upon by NVIDIA for their VXGI (Voxel Global Illumination) technology [S37, S44, unofficial]. The method builds on the concept of beam tracing and radiosity, adapting them for real-time by using voxelized scene representations and GPU-friendly cone tracing [S3, S35, unofficial]. It has since been implemented in various engines and research projects, including OGRE, Three.js, and custom game engines [S33, S27, S42, unofficial].

## Sources
[S1] Voxel grid traversal algorithm - GameDev.net, https://gamedev.net/forums/topic/695881-voxel-grid-traversal-algorithm/?page=1, fetched 2026-10-25 (unofficial)
[S2] Interactive Indirect Illumination Using Voxel Cone Tracing, https://doi.org/10.1111/j.1467-8659.2011.02063.x, fetched 2026-10-26
[S3] Real-Time Global Illumination Using OpenGL And Voxel Cone Tracing, https://doi.org/10.48550/arxiv.2104.00618, fetched 2026-10-26 (unofficial)
[S4] NetLight: Cloud Baked Indirect Illumination, https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=8031&context=etd, fetched 2026-10-26 (unofficial)
[S5] How does voxel cone tracing work?, https://computergraphics.stackexchange.com/questions/5823/how-does-voxel-cone-tracing-work, fetched 2026-10-26 (unofficial)
[S6] Hard edges appearing in voxel cone tracing (how to remove them?), https://computergraphics.stackexchange.com/questions/7876/hard-edges-appearing-in-voxel-cone-tracing-how-to-remove-them, fetched 2026-10-26 (unofficial)
[S7] Strange Voxel Cone Tracing Results, https://stackoverflow.com/questions/51688914/strange-voxel-cone-tracing-results, fetched 2026-10-26 (unofficial)
[S8] Real-Time Ray Traced Voxel Global Illumination, https://doi.org/10.34626/0vdq-7m27, fetched 2026-10-26 (unofficial)
[S9] Friduric/voxel-cone-tracing, https://github.com/Friduric/voxel-cone-tracing, fetched 2026-10-26 (unofficial)
[S10] kbladin/Voxel_Cone_Tracing, https://github.com/kbladin/Voxel_Cone_Tracing, fetched 2026-10-26 (unofficial)
[S11] AlerianEmperor/Voxel-Cone-Tracing, https://github.com/AlerianEmperor/Voxel-Cone-Tracing, fetched 2026-10-26 (unofficial)
[S12] kakashidinho/VoxelConeTracingMetal, https://github.com/kakashidinho/VoxelConeTracingMetal, fetched 2026-10-26 (unofficial)
[S13] latencyhiding/voxel_cone_tracing, https://github.com/latencyhiding/voxel_cone_tracing, fetched 2026-10-26 (unofficial)
[S14] righier/gidemo, https://github.com/righier/gidemo, fetched 2026-10-26 (unofficial)
[S15] AnotherHermit/VoxelConeTracingMobile, https://github.com/AnotherHermit/VoxelConeTracingMobile, fetched 2026-10-26 (unofficial)
[S16] maritim/Voxel-Cone-Tracing, https://github.com/maritim/Voxel-Cone-Tracing, fetched 2026-10-26 (unofficial)
[S17] HectorArellanoDev/WebGPUVoxelConeTracing, https://github.com/HectorArellanoDev/WebGPUVoxelConeTracing, fetched 2026-10-26 (unofficial)
[S18] ZJU-Lv/VXGI-Renderer, https://github.com/ZJU-Lv/VXGI-Renderer, fetched 2026-10-26 (unofficial)
[S19] stormouse/voxel-cone-tracing-cs580, https://github.com/stormouse/voxel-cone-tracing-cs580, fetched 2026-10-26 (unofficial)
[S20] HanetakaChou/Voxel-Cone-Tracing, https://github.com/HanetakaChou/Voxel-Cone-Tracing, fetched 2026-10-26 (unofficial)
[S21] Oshanath/Voxel-Cone-Tracing, https://github.com/Oshanath/Voxel-Cone-Tracing, fetched 2026-10-26 (unofficial)
[S22] Nicogo1705/StrideVoxelGI, https://github.com/Nicogo1705/StrideVoxelGI, fetched 2026-10-26 (unofficial)
[S23] KKarol01/VoxelConeTracingGI, https://github.com/KKarol01/VoxelConeTracingGI, fetched 2026-10-26 (unofficial)
[S24] Fix voxel GI/AO cone tracing, https://github.com/armory3d/armory/pull/3343, fetched 2026-10-26 (unofficial)
[S25] feat: add voxel cone tracing renderer and comparison results, https://github.com/bhouston/three-fidelity/pull/228, fetched 2026-10-26 (unofficial)
[S26] Implementations tasklist, https://github.com/wzchua/graphic/issues/1, fetched 2026-10-26 (unofficial)
[S27] VXGINode: Voxel Cone Tracing for Diffuse GI., https://github.com/mrdoob/three.js/pull/34402, fetched 2026-10-26 (unofficial)
[S28] (PDF) High resolution sparse voxel DAGs - ResearchGate, https://www.researchgate.net/publication/262367808_High_resolution_sparse_voxel_DAGs, fetched 2026-10-27
[S29] jaafersheriff/Cloud-Renderer, https://github.com/jaafersheriff/Cloud-Renderer, fetched 2026-10-27 (unofficial)
[S30] Voxel Cone Tracing Renderer - Graphics Programming Portfolio, https://otaviopeixoto1.github.io/portfolio/vctgi/, fetched 2026-10-27 (unofficial)
[S31] PDF Interactive Indirect Illumination Using Voxel Cone Tracing, https://research.nvidia.com/sites/default/files/publications/GIVoxels-pg2011-authors.pdf, fetched 2026-10-27
[S32] PDF Voxel Cone Tracing Evaluation for Real-Time Applications, https://kth.diva-portal.org/smash/get/diva2:1886204/FULLTEXT01.pdf, fetched 2026-10-27 (unofficial)
[S33] Voxel Cone Tracing | OGRE - Open Source 3D Graphics Engine, https://www.ogre3d.org/2019/08/05/voxel-cone-tracing, fetched 2026-10-27 (unofficial)
[S34] Global Illumination Using Voxel Cone Tracing - Andrew Pham, https://andrewphamdotblog.wordpress.com/2019/07/29/voxel-cone-tracing/, fetched 2026-10-27 (unofficial)
[S35] Voxel Cone Tracing - GitHub, https://raw.githubusercontent.com/righier/gidemo/master/report.pdf, fetched 2026-10-27 (unofficial)
[S36] Voxel Cone Traced Global Illumination - Leif Node, https://leifnode.com/2015/05/voxel-cone-traced-global-illumination/, fetched 2026-10-27 (unofficial)
[S37] Implementing Voxel Cone Tracing, http://simonstechblog.blogspot.com/2013/01/implementing-voxel-cone-tracing.html, fetched 2026-10-27 (unofficial)
[S38] Global illumination using voxel cone tracing, https://core.ac.uk/download/129401140.pdf, fetched 2026-10-27 (unofficial)
[S39] Deferred Voxel Shading for Real Time Global Illumination, https://jose-villegas.github.io/post/deferred_voxel_shading/, fetched 2026-10-27 (unofficial)
[S40] How does voxel cone tracing work?, https://computergraphics.stackexchange.com/questions/5823, fetched 2026-10-28 (unofficial)
[S41] #AltDevBlog » Implementing Voxel Cone Tracing, https://jahej.com/alt/2013_01_31_implementing-voxel-cone-tracing.html, fetched 2026-10-28 (unofficial)
[S42] Voxel-based Global Illumination – Wicked Engine, https://turanszkij.wordpress.com/2017/08/30/voxel-based-global-illumination/, fetched 2026-10-28 (unofficial)
[S43] Gazebo Sim: Global Illumination, https://gazebosim.org/api/sim/8/global_illumination.html, fetched 2026-10-28
[S44] Voxel Cone Tracing and Sparse Voxel Octree for Real-time ..., https://developer.download.nvidia.com/GTC/PDF/GTC2012/PresentationPDF/SB134-Voxel-Cone-Tracing-Octree-Real-Time-Illumination.pdf, fetched 2026-10-30 (unofficial)
