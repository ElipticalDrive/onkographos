# Standard volume rendering equation

Also called: Volume Rendering Formula, Classical volume rendering, Volumetric Rendering Formula, Volumetric Rendering Equation, Volumetric Rendering Integral

## Overview
The standard volume rendering equation computes the final pixel color by integrating the light emitted or scattered by a participating medium along a camera ray, attenuated by the medium's extinction [S1, unofficial][S3, unofficial][S33]. It solves the problem of synthesizing images from 3D volumetric data (such as smoke, clouds, or medical scans) by treating the scene as a continuous field of density and color, rather than a collection of surfaces [S9, unofficial][S10, unofficial]. Unlike [Green's Propagator for Participating Media](1222-green-s-propagator-for-participating-media.md), which focuses on the propagation of light through the medium's internal structure, or [Refractive Radiative Transfer Equation](15236-refractive-radiative-transfer-equation.md), which accounts for bending light paths, the standard equation assumes straight-line ray transport and typically neglects multiple scattering within the volume for its basic form [S7][S27, unofficial]. It serves as the foundational integral for [NeRF Rendering Formula](1362-nerf-rendering-formula.md) and [Discrete Volume Transmittance Integration](3905-discrete-volume-transmittance-integration.md) [S41, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A ray defined by origin $o$ and direction $d$; near plane $t_n$ and far plane $t_f$; a volume density field $\sigma(x)$; a color/radiance field $c(x, d)$ (often view-dependent); and a background color $C_{bg}$ [S53].
*   **Output:** The final pixel color $C(r)$.

**Data Structures:**
The method operates on a sequence of $N$ sample points along the ray [G]. Each sample $i$ at parameter $t_i$ (where $t_n \le t_i \le t_f$) requires:
*   Position: $x_i = o + t_i d$ [G].
*   Density: $\sigma_i = \sigma(x_i)$
*   Color: $c_i = c(x_i, d)$
*   Step size: $\delta_i = t_{i+1} - t_i$ (distance to next sample) [G].

**Formulas:**
The continuous form of the equation is [S15, unofficial][S35]:
$$ C(r) = \int_{t_n}^{t_f} T(t) \sigma(r(t)) c(r(t), d) \, dt + T(t_f) C_{bg} $$
where transmittance $T(t)$ is the probability that light travels from the near plane to $t$ without interaction:
$$ T(t) = \exp\left( -\int_{t_n}^{t} \sigma(r(s)) \, ds \right) $$

The discrete approximation, used in implementation, sums contributions from $N$ samples [S13][S41, unofficial]:
$$ C(r) = \sum_{i=1}^{N} T_i \alpha_i c_i + T_{N+1} C_{bg} $$
where:
*   $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$ is the opacity of segment $i$ [S19, unofficial][S41, unofficial].
*   $T_i = \exp\left( -\sum_{j=1}^{i-1} \sigma_j \delta_j \right) = \prod_{j=1}^{i-1} (1 - \alpha_j)$ is the accumulated transmittance to sample $i$ [S11][S41, unofficial].
*   $T_{N+1} = \prod_{j=1}^{N} (1 - \alpha_j)$ is the transmittance after the last sample [S1, unofficial][S2, unofficial].

**Parameters:**
*   $N$: Number of samples per ray. Not given in the sources.
*   $\sigma_i$: Volume density. Must be non-negative.
*   $c_i$: Emitted or scattered radiance.

**Steps:**
1.  Cast a ray $r(t) = o + td$ from the camera through the pixel center, bounded by $t_n$ and $t_f$ [S16][S31, unofficial].
2.  Initialize accumulated transmittance $T = 1.0$ and accumulated color $C_{acc} = (0, 0, 0)$ [S2, unofficial][S34, unofficial].
3.  For each sample $i$ from $1$ to $N$:
    a. Calculate position $x_i = o + t_i d$ [G].
    b. Query density $\sigma_i$ and color $c_i$ from the volume representation [S41, unofficial].
    c. Calculate segment length $\delta_i = t_{i+1} - t_i$ [S13].
    d. Calculate opacity $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$ [S19, unofficial][S41, unofficial].
    e. Calculate weight $w_i = T \cdot \alpha_i$ [G].
    f. Add contribution to accumulator: $C_{acc} \leftarrow C_{acc} + w_i c_i$ [S41, unofficial].
    g. Update transmittance: $T \leftarrow T \cdot (1 - \alpha_i)$ [S2, unofficial][S41, unofficial].
    h. If $T < \epsilon$ (e.g., $10^{-4}$), break loop (early ray termination) [S2, unofficial][S37, unofficial].
4.  Add background contribution: $C_{final} = C_{acc} + T \cdot C_{bg}$ [S1, unofficial][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def standard_volume_rendering(ray_origin, ray_direction, t_near, t_far, num_samples, 
                              query_density, query_color, background_color, epsilon=1e-4):
    """
    Renders a pixel using the standard volume rendering equation.
    
    Args:
        ray_origin: list of 3 floats, camera origin.
        ray_direction: list of 3 floats, normalized ray direction.
        t_near: float, near plane distance (intersection with volume bounds).
        t_far: float, far plane distance (intersection with volume bounds).
        num_samples: int, number of discrete samples along the ray.
        query_density: function, returns float density sigma at position x.
        query_color: function, returns list of 3 floats color c at position x and direction d.
        background_color: list of 3 floats, color behind the volume.
        epsilon: float, threshold for early termination.
        
    Returns:
        list of 3 floats, final pixel color.
    """
    # Guard against invalid bounds or zero samples
    if num_samples <= 0 or t_far <= t_near:
        return background_color
        
    # 1. Initialize accumulators
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_transmittance = 1.0
    
    # 2. Define sample points
    # Equidistant sampling between near and far planes
    step_size = (t_far - t_near) / num_samples
    
    for i in range(num_samples):
        # Calculate current sample position parameter t
        t = t_near + (i + 0.5) * step_size
        
        # Calculate 3D position
        pos = [ray_origin[j] + ray_direction[j] * t for j in range(3)]
        
        # Query volume properties
        sigma = query_density(pos)
        color = query_color(pos, ray_direction)
        
        # Calculate opacity for this segment
        # alpha = 1 - exp(-sigma * delta_t)
        alpha = 1.0 - math.exp(-sigma * step_size)
        
        # Calculate weight: transmittance * opacity
        weight = accumulated_transmittance * alpha
        
        # Accumulate color
        accumulated_color = [accumulated_color[j] + weight * color[j] for j in range(3)]
        
        # Update transmittance: T_new = T_old * (1 - alpha)
        accumulated_transmittance *= (1.0 - alpha)
        
        # Early termination if the ray is fully opaque
        if accumulated_transmittance < epsilon:
            break
            
    # 3. Add background color attenuated by final transmittance
    final_color = [accumulated_color[j] + accumulated_transmittance * background_color[j] for j in range(3)]
    
    return final_color
```

**Edge Cases and Pitfalls:**
*   **Precision:** If $\sigma_i \delta_i$ is very large, $\alpha_i$ approaches 1. If $\sigma_i \delta_i$ is very small, $\alpha_i \approx \sigma_i \delta_i$ [G].
*   **Boundary Conditions:** The ray must correctly intersect the volume bounds. If the ray misses the volume, $T$ remains 1 and $C_{acc}$ remains 0, returning $C_{bg}$ [G].
*   **Heterogeneity:** The method assumes $\sigma$ and $c$ can be queried at any point. For voxel data, interpolation (e.g., trilinear) is required [S5, unofficial][S37, unofficial].

## Subtopics

### [NeRF Rendering Formula](1362-nerf-rendering-formula.md)
The NeRF Rendering Formula computes the final pixel color by accumulating weighted contributions of samples along a ray, where the weight of each sample is determined by its opacity and the cumulative transmittance of all preceding samples. It solves the problem of synthesizing novel views from a set of input images by treating the scene as a continuous volumetric radiance field, approximating the single-path light transport assumption. Unlike [Standard volume rendering equation](1165-standard-volume-rendering-equation.md), which is a general physical model, this formula is specifically parameterized for neural radiance fields where density and color are learned by neural networks, and it explicitly supports background color blending and packed ray indices for efficient GPU implementation.

### [Discrete Volume Transmittance Integration](3905-discrete-volume-transmittance-integration.md)
Discrete Volume Transmittance Integration computes the probability that light travels between two points in a participating medium without being absorbed or scattered by numerically integrating the extinction coefficient along the ray path. It solves the visibility problem in heterogeneous media where the extinction coefficient varies spatially, replacing the continuous integral of the Beer-Lambert law with a discrete summation. Unlike [Analytic Transmittance Integration](5116-analytic-transmittance-integration.md) which relies on closed-form solutions for simple geometries, or [Unbiased Line Integration](9583-unbiased-line-integration.md) which samples continuously, this method discretizes the ray path into fixed or variable segments and evaluates transmittance piecewise. It sets itself apart by explicitly handling material heterogeneity, allowing different transparent materials or varying densities within a single traversal path.

### [Sub-interval Radiative Transfer Equation (RTE) Combination](3971-sub-interval-radiative-transfer-equation-rte-combination.md)
Sub-interval RTE Combination is a method for computing full-interval radiance and optical depth by partitioning the integration path of the Radiative Transfer Equation (RTE) at an intermediate point, allowing solutions from multiple slice planes to be combined. It solves the problem of visualizing participating media (such as smoke and fire) by rendering one partially transparent slice at a time and merging them using video hardware, rather than integrating over the entire volume in a single pass. It differs from [Standard volume rendering equation](1165-standard-volume-rendering-equation.md) by processing data in discrete 2D slices rather than a continuous ray integral, and from [Discrete Volume Transmittance Integration](3905-discrete-volume-transmittance-integration.md) by relying on hardware compositing of pre-solved slice radiance rather than per-sample accumulation.

### [Volume Integral Attenuation](7263-volume-integral-attenuation.md)
Volume Integral Attenuation is a method for computing cumulative attenuated information along a ray in participating media, accounting for light angle and density decay. It differs from the standard volume rendering equation by explicitly integrating the product of incident light, density, and an exponential attenuation term over the ray parameter. It is distinct from NeRF Rendering Formula [1362-nerf-rendering-formula.md] and Discrete Volume Transmittance Integration [3905-discrete-volume-transmittance-integration.md].

### [Distance Sampling](8978-distance-sampling.md)
Distance sampling is a Monte Carlo technique used to estimate the Volume Rendering Equation (VRE) by importance sampling the medium extinction transmittance to determine the free flight distance (distance to the next collision). It distributes samples along the current path segment according to the local transmittance, ignoring the overall shape of the medium. It is primarily applied to homogeneous media where the extinction coefficient is constant. Compared to [Whole Volume Distance Sampling](9002-whole-volume-distance-sampling.md), which accounts for global geometry, distance sampling relies on simple local assumptions, leading to higher variance in complex occluded scenes but good performance at very low sample counts.

### Neural Volumes rendering formula
Computes ray color using a transmittance formulation where opacity is treated as absolute and ray-independent, clipped to a maximum value of 1 [S11]. The transmittance is defined as $T_i = \min \left\{ 1, \sum_{j=1}^{i-1} \exp(-\delta_i \sigma_i) \right\}$ [S11]. The color is $\hat{C}(\mathbf{r}) = \sum_{i=1}^N (T_i - T_{i+1}) \mathbf{c}_i$ [S11]. In this formula, the fraction of the ray contributed by sample $i$ depends only on the opacity and sampling distance of sample $i$, whereas the standard formula makes it dependent on all preceding samples [S11]. On 8 synthetic NeRF scenes at fixed resolution $256^3$ with RMSProp optimizer, it achieves a mean PSNR of 26.05, SSIM of 0.893, and LPIPS of 0.160 [S11].

### Physical Quantity Measurement via Optical Depth
Uses opacities in the radiative transfer equation to compute physical quantities (mass, momentum, kinetic energy) by measuring optical depth instead of intensity [S56]. Opacities are defined as $\alpha_M = \rho$ (for mass $M$), $\alpha_P = \rho v$ (for momentum $P$), $\alpha_E = 0.5 \rho v^2$ (for kinetic energy $E$), where $\rho$ is gas density and $v$ is velocity [S56]. This is useful when outflows are misaligned with grid axes, making direct measurement from simulation data difficult [S56].

### Path Integral Formulation of VRE
A path integral formulation of the VRE where the measurement contribution function $f(X)$ includes transmittance $T$ and phase function $\rho_m$ for volume interactions, unlike the vacuum rendering equation which uses BRDF [S51, unofficial]. The functions $G$ (geometry), $L_e$ (emission), and $\rho_m$ (phase function) must differentiate between points on a surface (reducing to rendering equation) and points in the medium (applying transmission coefficients) [S51, unofficial].

### Multi-scale Volumetric Rendering Equation
A volumetric rendering equation describing radiative transfer in discrete random media, extending the conventional VRE to support spatially-varying particle size distributions (PSD) and multi-scale optical properties [S57].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot P)$, where $N$ is the number of samples per ray and $P$ is the number of pixels (rays) [S21, unofficial][S44, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Linear with respect to the number of samples. Early ray termination (when transmittance drops below a threshold) can significantly reduce average sample count in dense regions [S2, unofficial][S37, unofficial].
*   **Strengths:** Physically plausible for single-scattering media; simple to implement; forms the basis for many modern neural rendering techniques [S1, unofficial][S10, unofficial].
*   **Limitations:** Neglects multiple scattering, which can lead to inaccuracies in dense media like fog or smoke [S7][S27, unofficial]; requires many samples for smooth results in heterogeneous media [S29].
*   **When to use:** Direct volume visualization of medical data, simple participating media (smoke, clouds), and as the core integration step in neural radiance fields [S6][S10, unofficial][S37, unofficial].
*   **When not to use:** Scenes requiring accurate multiple scattering effects, or when real-time performance is critical and the volume is very large (consider [Sub-interval Radiative Transfer Equation (RTE) Combination](3971-sub-interval-radiative-transfer-equation-rte-combination.md) or hardware-accelerated raycasting) [S6][S1, unofficial].

## Background
The standard volume rendering equation is the integral solution to the Radiative Transfer Equation (RTE) [S3, unofficial][S33]. It was formalized in the context of computer graphics by Max in 1995, who described the emission-absorption model for direct volume visualization [S9, unofficial][S42, unofficial]. The equation represents the accumulation of light scattered into a ray's direction along its path through a volume, including attenuation and background transmission [S3, unofficial]. It is widely used in medical imaging, scientific visualization, and increasingly in neural rendering (NeRF) [S6][S10, unofficial][S37, unofficial].

## Sources
[S1] An Introduction to Volume Rendering, https://scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/intro-volume-rendering.html, fetched 2026-10-25 (unofficial)
[S2] The Ray-Marching Algorithm, https://scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/ray-marching-algorithm.html, fetched 2026-10-25 (unofficial)
[S3] From the Radiative Transfer Equation to the Volume Rendering Equation, https://scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/volume-rendering-summary-equations.html, fetched 2026-10-25 (unofficial)
[S4] Interactive Volume Rendering Techniques, https://www.scribd.com/document/479714183/Interactive-Volume-Rendering-with-Ray-Tracing, fetched 2026-10-25 (unofficial)
[S5] Direct rendering of multiresolution decomposed volume data., https://doi.org/10.82465/4870, fetched 2026-10-26 (unofficial)
[S6] Visual Expression of Volumetric Smoke Animation by Dynamic Luminance Information, https://doi.org/10.12792/icisip2019.023, fetched 2026-10-28
[S7] Property and Lighting Manipulations for Static Volume Stylization Using a Painting Metaphor, https://doi.org/10.1109/TVCG.2014.13, fetched 2026-10-26
[S8] VIDILabs/instantvnr, https://github.com/VIDILabs/instantvnr, fetched 2026-10-26 (unofficial)
[S9] Visualisation de données volumiques massives : application aux données sismiques, https://hal.univ-lorraine.fr/tel-01752737v1, fetched 2026-10-26 (unofficial)
[S10] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S11] Plenoxels: Radiance Fields without Neural Networks, https://doi.org/10.1109/cvpr52688.2022.00542, fetched 2026-10-26
[S12] Interactive Volume-Rendering Techniques for Medical Data Visualization, https://doi.org/10.2312/diss.20018138, fetched 2026-10-26 (unofficial)
[S13] MERF: Memory-Efficient Radiance Fields for Real-time View Synthesis in Unbounded Scenes, https://doi.org/10.1145/3592426, fetched 2026-10-26
[S14] Method of Volume Rendering for Visualization Three-Dimensional Data in X-Ray Computed Tomography, https://doi.org/10.14529/ctcr160401, fetched 2026-10-26
[S15] Efficient Encoding of Graphics Primitives with Simplex-based Structures, https://doi.org/10.48550/arxiv.2311.15439, fetched 2026-10-26 (unofficial)
[S16] Strata-NeRF : Neural Radiance Fields for Stratified Scenes, https://arxiv.org/abs/2308.10337v1, fetched 2026-10-26
[S17] Improving Robustness for Joint Optimization of Camera Poses and Decomposed Low-Rank Tensorial Radiance Fields, https://doi.org/10.48550/arxiv.2402.13252, fetched 2026-10-26 (unofficial)
[S18] Real-Time Mono- and Multi-Volume Rendering of Large Medical Datasets on Standard PC Hardware, https://doi.org/10.2312/diss.20058170, fetched 2026-10-26 (unofficial)
[S19] ashawkey/stable-dreamfusion, https://github.com/ashawkey/stable-dreamfusion, fetched 2026-10-26 (unofficial)
[S20] Ray–tracing of multiresolution B–Spline volumes, https://doi.org/10.3929/ethz-a-006651431, fetched 2026-10-26 (unofficial)
[S21] wyh1309/hpc_foundational_demos, https://github.com/wyh1309/hpc_foundational_demos, fetched 2026-10-26 (unofficial)
[S22] damn8daniel/nerf-from-scratch, https://github.com/damn8daniel/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S23] yashtmy/nerf-3d-vision, https://github.com/yashtmy/nerf-3d-vision, fetched 2026-10-26 (unofficial)
[S24] Compression Domain Volume Rendering for Distributed ..., https://cgl.ethz.ch/Downloads/Publications/Tutorials/1998/tu_Gro98-4.pdf, fetched 2026-10-26 (unofficial)
[S25] KaanAres10/Volume-Rendering, https://github.com/KaanAres10/Volume-Rendering, fetched 2026-10-26 (unofficial)
[S26] Mastering Volume Rendering in CT Scans - numberanalytics.com, https://www.numberanalytics.com/blog/mastering-volume-rendering-ct-scans, fetched 2026-10-26 (unofficial)
[S27] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S28] Evaluate Geometry of Radiance Fields with Low-Frequency Color Prior, https://doi.org/10.1609/aaai.v38i2.27938, fetched 2026-10-26
[S29] Preface: A Data-driven Volumetric Prior for Few-shot Ultra High-resolution Face Synthesis, https://doi.org/10.1109/iccv51070.2023.00315, fetched 2026-10-27
[S30] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S31] | Evolve, https://www.evolvebenchmark.com/blog-posts/intro-to-rendering-of-animated-volumetric-models-in-breda, fetched 2026-10-27 (unofficial)
[S32] [Graphics] Volume Rendering - GitHub Pages, https://leeyngdo.github.io/blog/computer-graphics/2024-03-28-volume-rendering/, fetched 2026-10-27 (unofficial)
[S33] 14 Rendering Volume and Subsurface Scattering - Foundations of Visual ..., https://learnvisualcomputing.github.io/rendering-rte.html, fetched 2026-10-27
[S34] PDF Production Volume Rendering - Clemson University, https://jtessen.people.clemson.edu/reports/papers_files/ProdVolRender.pdf, fetched 2026-10-27 (unofficial)
[S35] PDF Volume Feature Rendering for Fast Neural Radiance Field Reconstruction, https://papers.neurips.cc/paper_files/paper/2023/file/ce182e31662883d4decc84a0255335b6-Paper-Conference.pdf, fetched 2026-10-27
[S36] (PDF) Volume Feature Rendering for Fast Neural Radiance Field ..., https://www.researchgate.net/publication/371136390_Volume_Feature_Rendering_for_Fast_Neural_Radiance_Field_Reconstruction, fetched 2026-10-27 (unofficial)
[S37] GPU-accelerated single-pass volumetric raycasting in Qt ..., https://martinopilia.com/posts/2018/09/17/volume-raycasting.html, fetched 2026-10-27 (unofficial)
[S38] Image-Space Tensor Field Visualization Using a LIC-like Method, https://doi.org/10.1007/978-3-642-21608-4_11, fetched 2026-10-27 (unofficial)
[S39] Volume Rendering Volume Rendering, https://docslib.org/doc/1400821/volume-rendering, fetched 2026-10-28 (unofficial)
[S40] High-Quality Pre-Integrated Volume Rendering Using ..., https://www3.cs.stonybrook.edu/~mueller/teaching/cse616/engel.pdf, fetched 2026-10-28
[S41] Volume Rendering Integral: Definition & AI/ML Use, https://inferensys.com/glossary/neural-radiance-fields-and-spatial-computing/neural-scene-representations/volume-rendering-integral, fetched 2026-10-28 (unofficial)
[S42] PDF Direct Volume Rendering, https://www.cs.unh.edu/~cs880/lectureNotes/DVR.pdf, fetched 2026-10-28 (unofficial)
[S43] Volumetric Rendering - Computer Graphics Learning, https://cglearn.eu/pub/advanced-computer-graphics/volumetric-rendering, fetched 2026-10-28 (unofficial)
[S44] A Surge in NeRF | Yue Yu - GitHub Pages, https://yconquesty.github.io/blog/ml/nerf/, fetched 2026-10-28 (unofficial)
[S45] Rugularizing generalizable neural radiance field with limited-view images, https://link.springer.com/article/10.1007/s40747-024-01696-6, fetched 2026-10-29
[S46] ChatGPT version of Ct Volume Rendering, https://www.flyriver.com/s/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S47] 5. Displaying data — ParaView Documentation 6.2.0 documentation, https://docs.paraview.org/en/latest/UsersGuide/displayingData.html, fetched 2026-10-29
[S48] NeRF — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-NeRF_SOTA_Updated.html, fetched 2026-10-29 (unofficial)
[S49] PDF Real-Time Light Transport in Analytically Integrable Participating Media, https://cgg.mff.cuni.cz/~tomas/publications/pub-thesis-real-time-scattering/thesis.pdf, fetched 2026-10-29 (unofficial)
[S50] 7.6. Neural Radiance Fields for Drones, https://www.roboticsbook.org/S76_drone_learning.html, fetched 2026-10-29 (unofficial)
[S51] PDF A null-scattering path integral formulation of light transport, https://steven.schuerstedt.com/wp-content/uploads/2020/10/schuerstedt.pdf, fetched 2026-10-29 (unofficial)
[S52] A Null-Scattering Path Integral Formulation of Light Transport, https://www.scribd.com/document/1067625811/A-Null-scattering-Path-Integral-Formulation-of-Light-Transport, fetched 2026-10-29 (unofficial)
[S53] NeRF-SDP: Efficient Generalizable Neural Radiance Field with Scene Depth Perception, https://doi.org/10.1145/3595916.3626380, fetched 2026-10-30
[S54] Dual-Camera All-in-Focus Neural Radiance Fields, https://doi.org/10.1109/tpami.2025.3537178, fetched 2026-10-30
[S55] ボリュームレンダリング方程式(Volume Rendering Equation) 2, https://rayspace.xyz/notes/VLTE2/, fetched 2026-10-30 (unofficial)
[S56] The physics of volume rendering, https://arxiv.org/abs/1410.6022v1, fetched 2026-10-26
[S57] Rendering discrete participating media using geometrical optics approximation, https://doi.org/10.1007/s41095-021-0253-5, fetched 2026-10-26
