# Discrete Volume Rendering Integral

Also called: Discretized Volume Rendering Integral, Volume Rendering Integral Approximation, Volume Rendering Integration (Riemann Sum), Volume Rendering Equation Discrete, Volume Rendering Equation (Discrete Alpha-Compositing)

## Overview
The Discrete Volume Rendering Integral (DVRI) is the numerical approximation of the continuous Volume Rendering Equation (VRE) used in direct volume ray casting [S6, S9, unofficial]. It solves the problem of computing the radiance reaching the eye by discretizing the ray segment passing through the volume into $N$ intervals and evaluating a Riemann sum of emission and attenuation [S1][S6, S9, unofficial].

## How it works
**Inputs:**
- Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ (normalized) [G].
- Entry parameter $t_{in}$ and exit parameter $t_{out}$ where the ray intersects the volume boundary [S4, unofficial].
- Number of samples $N$ (or step size $\Delta s = (t_{out} - t_{in})/N$) [S22].
- Volume data structure supporting trilinear interpolation of scalar density $\sigma$ and color $c$ [S17, unofficial].
- Transfer function mapping scalar value to opacity $\alpha_{sample}$ and color $C_{sample}$ [S24, unofficial].

**Outputs:**
- Final pixel color $C_{final}$ (RGB) and accumulated opacity $\alpha_{final}$ [S1].

**Data Structures:**
- **Volume Grid:** A 3D array of scalar values (density) and optionally color values [S1].
- **Ray State:** Accumulated color $C_{acc}$ (RGB vector), accumulated opacity $\alpha_{acc}$ (scalar), and transmittance $T$ (scalar) [G].

**Numbered Steps:**

1.  **Initialization:**
    Set accumulated color $C_{acc} = (0, 0, 0)$ and accumulated opacity $\alpha_{acc} = 0$ [S23, unofficial].
    Calculate step size $\Delta s = (t_{out} - t_{in}) / N$ [S9, unofficial][S22].
    Set current parameter $t = t_{in}$ [G].

2.  **Ray Marching Loop:**
    Iterate $i$ from $0$ to $N-1$:
    
    a. **Sample Position:**
    Calculate sample position $\mathbf{p} = \mathbf{o} + t \mathbf{d}$ [G].
    
    b. **Data Sampling:**
    Sample the scalar density $\sigma_{raw}$ and color $C_{raw}$ from the volume at $\mathbf{p}$ using trilinear interpolation [S1][S31, unofficial].
    
    c. **Transfer Function:**
    Map $\sigma_{raw}$ to opacity $\alpha_{sample}$ and color $C_{sample}$ [G].
    Common mapping for opacity: $\alpha_{sample} = 1 - \exp(-\sigma_{raw} \Delta s)$ [S7, unofficial][S10][S17, unofficial].
    The color $C_{sample}$ is typically the result of applying a color transfer function to $\sigma_{raw}$, possibly modulated by shading (e.g., Phong model using gradients) [S8, S31, unofficial].
    
    d. **Transmittance Calculation:**
    Calculate the transmittance $T_i$ entering the current segment [S10]. This is the probability of light passing through all previous segments without being absorbed or scattered out of the view direction [G].
    $$ T_i = \prod_{j=0}^{i-1} (1 - \alpha_j) = \exp\left(-\sum_{j=0}^{i-1} \sigma_j \Delta s\right) $$
    [S10][S17, S21, S32, unofficial].
    In implementation, $T$ is updated incrementally: $t_{new} = t_{old} \times (1 - \alpha_{sample})$ [S34, unofficial].
    
    e. **Color Accumulation (Front-to-Back):**
    Compute the contribution of the current segment to the pixel color [G].
    $$ C_{contrib} = T_i \cdot C_{sample} \cdot \alpha_{sample} $$
    [S1][S9, S31, S34, unofficial].
    Update accumulated color:
    $$ C_{acc} \leftarrow C_{acc} + C_{contrib} $$
    [S1][S8, unofficial].
    
    f. **Opacity Accumulation:**
    Update accumulated opacity:
    $$ \alpha_{acc} \leftarrow \alpha_{acc} + T_i \cdot \alpha_{sample} $$
    [S1][S8, unofficial].
    Alternatively, using the recurrence for pre-multiplied color $\hat{C} = C \cdot \alpha$:
    $$ \hat{C}_{out} = \hat{C}_{in} + \hat{C}_{sample}(1 - \alpha_{in}) $$
    $$ \alpha_{out} = \alpha_{in} + \alpha_{sample}(1 - \alpha_{in}) $$
    [S1].
    
    g. **Advance Ray:**
    $t \leftarrow t + \Delta s$ [S22].
    
    h. **Early Termination:**
    If $T < \epsilon$ (where $\epsilon$ is a small threshold, e.g., $10^{-4}$), break the loop [S2, S8, S11, unofficial]. This is valid because the transmittance to subsequent samples will be negligible [G].

3.  **Final Color:**
    If a background color $C_{bg}$ is composited, it is added to the result [G]. If the volume is rendered over a black background, $C_{final} = C_{acc}$ [G]. If a non-black background is used, the background is attenuated by the final transmittance $T_{final} = 1 - \alpha_{acc}$:
    $$ C_{final} = C_{acc} + C_{bg} \cdot (1 - \alpha_{acc}) $$
    [S3, unofficial][S14].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def discrete_volume_rendering_integral(ray_origin, ray_direction, t_in, t_out, num_samples, volume_grid, transfer_function):
    """
    Computes the Discrete Volume Rendering Integral for a single ray.
    
    Args:
        ray_origin: vec3, origin of the ray.
        ray_direction: vec3, normalized direction of the ray.
        t_in: float, entry parameter of the ray into the volume.
        t_out: float, exit parameter of the ray from the volume.
        num_samples: int, number of discrete segments N.
        volume_grid: object, supports trilinear interpolation of density and color, and is_inside check.
        transfer_function: function, maps scalar density to (color, opacity).
        
    Returns:
        color: vec3, final pixel color.
        alpha: float, final accumulated opacity.
    """
    # 1. Boundary Check
    if t_in >= t_out or num_samples <= 0:
        return vec3(0.0, 0.0, 0.0), 0.0
        
    # 2. Initialization
    step_size = (t_out - t_in) / num_samples
    accumulated_color = vec3(0.0, 0.0, 0.0)
    accumulated_alpha = 0.0
    transmittance = 1.0  # T_0 = 1
    
    current_t = t_in
    
    # 3. Ray Marching Loop
    for i in range(num_samples):
        # a. Boundary & Advance Check
        if current_t >= t_out:
            break
            
        # b. Sample Position
        sample_pos = ray_origin + ray_direction * current_t
        
        # c. Data Sampling (skip points outside volume bounds)
        if not volume_grid.is_inside(sample_pos):
            current_t += step_size
            continue
            
        density = volume_grid.sample_density(sample_pos)
        raw_color = volume_grid.sample_color(sample_pos)
        
        # d. Transfer Function
        alpha_sample = 1.0 - math.exp(-density * step_size)
        sample_color = transfer_function(density, raw_color)
        
        # e. Color Accumulation (Front-to-Back)
        accumulated_color = accumulated_color + transmittance * sample_color * alpha_sample
        
        # f. Opacity Accumulation
        accumulated_alpha = accumulated_alpha + transmittance * alpha_sample
        
        # g. Update Transmittance for next step
        transmittance = transmittance * (1.0 - alpha_sample)
        
        # h. Early Termination
        if transmittance < 1e-4:
            break
            
        # i. Advance Ray
        current_t = current_t + step_size
        
    # 4. Final Color
    # Assuming black background. If background color C_bg is provided:
    # accumulated_color = accumulated_color + C_bg * (1.0 - accumulated_alpha)
    
    return accumulated_color, accumulated_alpha
```

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** If the ray does not intersect the volume ($t_{in} \ge t_{out}$), return the background color immediately [S3, unofficial].
- **Aliasing:** If $\Delta s$ is too large relative to the frequency of the volume data, aliasing artifacts occur. Adaptive step sizes may be required [S1][S24, unofficial].
- **Degenerate Input:** If $t_{in} = t_{out}$, the ray has zero length inside the volume; return background color [S3, unofficial].

## Subtopics

### [Eye Align](849-eye-align.md)
Eye Align is a sample placement strategy for volume raycasting where the first sample point inside the volume is calculated relative to the eye position, creating a sampling pattern across pixels that forms concentric lines. It sets itself apart from siblings like [Entry Align](855-entry-align.md) by aligning samples to the viewer's perspective rather than the volume entry boundary, which can introduce specific aliasing artifacts at the ray endpoints.

### [Self-Attenuation Integral Evaluation](1085-self-attenuation-integral-evaluation.md)
Self-Attenuation Integral Evaluation computes the self-attenuation integral for a ray passing through a pixel, where the integrand involves a normalized 3D Gaussian and an exponential attenuation term based on the cumulative integral of that Gaussian. It solves the problem of analytically evaluating the volume rendering integral for 3D Gaussian primitives, ensuring physical correctness in density estimation by explicitly modeling self-attenuation. It is distinguished from sibling methods like [Eye Align](849-eye-align.md) and [Partial Pre-Integration](1148-partial-pre-integration.md) by its reliance on a closed-form substitution of the cumulative distribution function rather than numerical discretization.

### [Partial Pre-Integration](1148-partial-pre-integration.md)
Partial Pre-Integration is a volume ray integration technique that improves ray integration approximation by pre-integrating part of the volume rendering integral into a 2D lookup table ($\Psi$ table) that is independent of the transfer function. Unlike previous pre-integration approaches that rely on specific transfer function attributes (requiring table recomputation upon changes), this method allows interactive transfer function updates without recomputing the table, while avoiding the heavy computational overhead of direct integral calculation. It provides superior accuracy compared to Average Color/Luminance approximations (eliminating artifacts like blue bleeding through yellow) and is visually indistinguishable from Linear Color/Luminance methods but an order of magnitude faster.

### [CPU Volume Raycasting](1258-cpu-volume-raycasting.md)
CPU Volume Raycasting is a direct volume rendering technique that computes the volume rendering integral by casting rays from the camera through each pixel into a voxel grid, accumulating color and opacity using front-to-back compositing. It is distinguished from GPU-based raycasting by its explicit multithreaded pixel processing on the CPU and from sibling discretization methods by its specific implementation of trilinear interpolation and early ray termination. Unlike [Eye Align](849-eye-align.md) which optimizes sampling positions, or [Partial Pre-Integration](1148-partial-pre-integration.md) which approximates integration over steps, this method performs per-sample evaluation with standard compositing [G].

### [Average Intensity Projection](1310-average-intensity-projection.md)
Average Intensity Projection (AIP) is a ray traversal scheme that computes the arithmetic mean of the sampled voxel intensities along a viewing ray, producing an X-ray-like projection image. Unlike Maximum Intensity Projection (MIP), which highlights high-attenuation structures like vessels or bones, AIP averages all encountered values, thereby reducing noise and improving contrast resolution for soft tissue and interstitial structures while obscuring high-contrast outliers. It serves as a complementary technique to MIP and Minimum Intensity Projection (MinIP) in medical CT post-processing.

### [Differential Sampling](1549-differential-sampling.md)
Differential sampling is a ray discretization strategy for volume raycasting that adapts the sampling density along a ray based on the view-dependent frequency of the image plane, ensuring the sampling rate respects the Nyquist limit. Unlike uniform sampling methods, it uses a quadratic sampling function $T(x)$ derived from ray differentials, allowing variable step sizes that are finer near the viewpoint and coarser further away, which prevents aliasing for features close to the camera.

### [In-Scattering Integral Approximation via Riemann Sum](1585-in-scattering-integral-approximation-via-riemann-sum.md)
This method approximates the continuous influx of light energy scattered toward the eye (in-scattering) along a camera ray segment by discretizing the integral into a sum of small rectangular areas. It solves the problem that the in-scattering integral has no analytical solution for general volume shapes and lighting scenarios, necessitating numerical approximation.

### [Zero Order Integration (Rectangle Rule)](2082-zero-order-integration-rectangle-rule.md)
Zero Order Integration approximates the continuous volume rendering integral by discretizing the ray into $n$ segments and assuming the extinction coefficient and emission are constant within each segment, effectively evaluating a Riemann sum using the rectangle rule. It sets itself apart from higher-order methods like [Runge-Kutta 4 (RK4) Integration](3158-runge-kutta-4-rk4-integration.md) by ignoring field variation within the step, and from [Partial Pre-Integration](1148-partial-pre-integration.md) by not requiring pre-computed lookup tables for transfer functions.

### [Volumetric Ray Tracing with Global Illumination](5676-volumetric-ray-tracing-with-global-illumination.md)
A rendering method for scenes containing both volumetric and geometric data that extends the standard ray tracing illumination equation to capture global illumination effects (shadows, reflections) and volume rendering effects (compositing, maximum-value projections) in a single image. It differs from pure volume rendering methods by explicitly handling geometric intersections and recursive ray paths, and from pure geometric ray tracing by forcing volumetric intersections to occur at grid locations, which introduces aliasing artifacts that increase with recursion depth.

### [Forward Projection with Trilinear Interpolation](10642-forward-projection-with-trilinear-interpolation.md)
Forward Projection with Trilinear Interpolation is a direct volume rendering technique that approximates the line integral of a discrete voxel volume by first constructing a continuous scalar field via tri-linear interpolation and then sampling this field at equidistant points along the ray. It separates the line-integral calculation into continuous volume construction and numerical integration. Unlike [Köhler's Method](1085-kohlers-method.md), which uses Simpson's rule for higher-order accuracy, this method uses a simple Riemann sum, requiring a significantly higher oversampling factor to achieve comparable accuracy.

### Low Albedo Discrete VRE (Alpha Blending Form)
A discrete VRE form derived by approximating transmittance using the first two terms of its Taylor series expansion and assuming low albedo ($\sigma_t \approx \sigma_a, \sigma_s \approx 0$) [S22]. The opacity is approximated as $\alpha_i \approx \sigma_a(p_i, \omega)\Delta s$ [S22]. The final color is computed as $C = \sum_{i=0}^{N-1} [ C_i \alpha_i \prod_{j=0}^{i-1} (1 - \alpha_j) ]$, where $C_i$ refers to emission $L_e(p_i, \omega)$ [S22]. This form is interpreted as alpha blending and differs from the standard discrete VRE by applying two further approximations (low albedo and Taylor series) and using emission instead of the source term [S22].

## Operating characteristics
- **Time Complexity:** $O(N \cdot P)$, where $N$ is the number of samples per ray and $P$ is the number of pixels [G]. The cost is linear with respect to the dataset size if all voxels are sampled, but early ray termination can reduce this significantly for opaque regions [S1].
- **Memory Complexity:** $O(V)$ for storing the volume data, where $V$ is the number of voxels [G]. The per-ray memory is $O(1)$ [S1].
- **Scaling:** Scales linearly with resolution and sample count. Early ray termination provides non-linear speedups for sparse volumes [S1].
- **Strengths:** Physically plausible when using exponential opacity, simple to implement, supports arbitrary transfer functions, allows early termination [S1].
- **Limitations:** Susceptible to aliasing if $N$ is too low; computationally expensive for dense volumes or high $N$; does not handle scattering in its basic form [S2, S23, unofficial].
- **When to use:** Direct volume rendering of scalar fields (medical imaging, scientific visualization) where transparency and internal structure are important [S1][S23, unofficial].
- **When not to use:** When real-time performance is critical for very dense volumes (consider [Sphere-Guided Volume Rendering](15265-sphere-guided-volume-rendering.md) or [Plane-Based Layered Volume Rendering](19290-plane-based-layered-volume-rendering.md)); when scattering effects are required (requires [In-Scattering Integral Approximation via Riemann Sum](1585-in-scattering-integral-approximation-via-riemann-sum.md)) [S1][S2, S23, unofficial].

## Background
The Discrete Volume Rendering Integral is based on the work of Williams et al. (1989), who introduced the front-to-back image-order volume rendering algorithm [S1]. The method discretizes the continuous Volume Rendering Equation, which describes the transport of light through participating media, into a Riemann sum [S21, unofficial]. The front-to-back compositing scheme, derived from the Porter-Duff "over" operator, allows for efficient early ray termination [S1][S9, unofficial].

## Sources
[S1] Efficient ray tracing of volume data, https://doi.org/10.1145/78964.78965, fetched 2026-10-25
[S2] Interactive volume ray tracing, https://doi.org/10.22028/d291-25931, fetched 2026-10-26 (unofficial)
[S3] An Introduction to Volume Rendering, https://scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/intro-volume-rendering.html, fetched 2026-10-25 (unofficial)
[S4] Direct rendering of multiresolution decomposed volume data., https://doi.org/10.82465/4870, fetched 2026-10-26 (unofficial)
[S5] AutoInt: Automatic Integration for Fast Neural Volume Rendering, https://doi.org/10.1109/cvpr46437.2021.01432, fetched 2026-10-26
[S6] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
[S7] Volume Rendering of Human Hand Anatomy, https://arxiv.org/abs/2411.18630v1, fetched 2026-10-26 (unofficial)
[S8] VIDILabs/instantvnr, https://github.com/VIDILabs/instantvnr, fetched 2026-10-26 (unofficial)
[S9] Visualisation de données volumiques massives : application aux données sismiques, https://hal.univ-lorraine.fr/tel-01752737v1, fetched 2026-10-26 (unofficial)
[S10] RGB-D Mapping and Tracking in a Plenoxel Radiance Field, https://doi.org/10.1109/wacv57701.2024.00331, fetched 2026-10-26
[S11] upupming/volume-rendering, https://github.com/upupming/volume-rendering, fetched 2026-10-26 (unofficial)
[S12] extrovert7986/Scientific-visualization-Ray-casting-volume-rendering, https://github.com/extrovert7986/Scientific-visualization-Ray-casting-volume-rendering, fetched 2026-10-26 (unofficial)
[S13] Smokeview (Version 6) A Tool for Visualizing Fire Dynamics Simulation Data Volume II : Technical Reference Guide, https://doi.org/10.6028/nist.sp.1017-2, fetched 2026-10-26 (unofficial)
[S14] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26
[S15] Visualization and Data Analysis for High-Performance Computing, https://doi.org/10.2172/1329547, fetched 2026-10-26 (unofficial)
[S16] DTIC ADA193649: Rendering of Surfaces from Volume Data,, https://archive.org/details/DTIC_ADA193649, fetched 2026-10-26 (unofficial)
[S17] samirangode/Volume-Rendering-and-Neural-Radiance-Fields, https://github.com/samirangode/Volume-Rendering-and-Neural-Radiance-Fields, fetched 2026-10-26 (unofficial)
[S18] Shyam-pi/Volume-Rendering-and-Neural-Radiance-Fields, https://github.com/Shyam-pi/Volume-Rendering-and-Neural-Radiance-Fields, fetched 2026-10-26 (unofficial)
[S19] browarsoftware/directvolumerenderingcpu, https://github.com/browarsoftware/directvolumerenderingcpu, fetched 2026-10-26 (unofficial)
[S20] Volume Rendering - Lei Mao's Log Book, https://leimao.github.io/blog/Volume-Rendering/, fetched 2026-10-26 (unofficial)
[S21] Differentiable Voronoi Ray Tracing Beyond Rasterization Speeds, https://arxiv.org/abs/2608.17682, fetched 2026-10-27 (unofficial)
[S22] 14 Rendering Volume and Subsurface Scattering - Foundations of Visual ..., https://learnvisualcomputing.github.io/rendering-rte.html, fetched 2026-10-27
[S23] Production Volume Rendering, https://cg.informatik.uni-freiburg.de/intern/seminar/volumeRenderingProductionFundamentals2011.pdf, fetched 2026-10-27 (unofficial)
[S24] Direct volume rendering of tree-based tetrahedral adaptive mesh refinement data, https://repository.bilkent.edu.tr/items/fcbc592a-2646-49af-8b84-67308b6fd3e9, fetched 2026-10-27 (unofficial)
[S25] PDF Direct Volume Rendering - KTH, https://www.kth.se/social/files/565e35dff27654457fb84363/08_VolumeRendering.pdf, fetched 2026-10-27 (unofficial)
[S26] GPU Ray Marching of Distance Fields, https://www2.compute.dtu.dk/pubdb/edoc/imm6392.pdf, fetched 2026-10-27 (unofficial)
[S27] PDF Direct Volume Rendering, https://www.cs.unh.edu/~cs880/lectureNotes/DVR.pdf, fetched 2026-10-28 (unofficial)
[S28] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S29] A Practical Evaluation of Popular Volume Rendering ..., https://courses.cs.duke.edu/spring03/cps296.8/papers/PracticalEvaluationofVolumeRenderingAlgorithms.pdf, fetched 2026-10-29
[S30] Volume Raycasting Sampling Revisited, https://osf.io/download/u9qnz/, fetched 2026-10-29 (unofficial)
[S31] Texture Mapping Based Volume Rendering, https://www.ciroduran.com/files/Tesis.pdf, fetched 2026-10-29 (unofficial)
[S32] Total Internal Reflection, https://avishek.net/2022/12/05/pytorch-guide-plenoxels-nerf-part-2.html, fetched 2026-10-29 (unofficial)
[S33] Volume Rendering - 体渲染公式, https://blog.csdn.net/weixin_40817208/article/details/129877878, fetched 2026-10-30 (unofficial)
[S34] CISC/CMPE 454, GPU Volume Rendering, https://watkins.cs.queensu.ca/~jstewart/454/notes/44/44-gpu-volume-rendering.html, fetched 2026-10-30 (unofficial)
