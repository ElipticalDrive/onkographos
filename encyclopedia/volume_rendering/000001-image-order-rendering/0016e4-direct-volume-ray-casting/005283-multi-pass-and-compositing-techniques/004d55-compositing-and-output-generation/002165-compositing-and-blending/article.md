# Compositing and Blending

Also called: Accumulate, Alternative Compositing Schemes, Blending Modes, First Hit, Maximum Intensity blending, Minimum Intensity blending

## Overview
Compositing and Blending defines the final stage of direct volume ray casting where sample contributions along a viewing ray are aggregated into a single pixel color [S1, unofficial][S2, unofficial]. It solves the problem of integrating volumetric data into a coherent 2D image by applying optical models or statistical reductions to the sequence of samples $(c_i, \alpha_i)$ [G]. It sets itself apart from [Volume Raycasting Output Generation](4277-volume-raycasting-output-generation.md) by focusing specifically on the sample accumulation logic rather than the broader output pipeline, and from [Projection and MIP Techniques](6305-projection-and-mip-techniques.md) by encompassing both integral-based optical blending and non-integral statistical projections [S1, unofficial][S2, unofficial].

## Shared principles
All methods in this family operate on a sequence of samples $(c_i, \alpha_i)$ encountered along a ray, where $c_i$ is the sample color (RGB) and $\alpha_i$ is the sample opacity (A) [G]. The core mechanism involves an accumulator state $(C_{acc}, \alpha_{acc})$ initialized to $(0, 0)$ (or background color/opacity) and updated iteratively for each sample [G].

The standard optical model assumes that light is emitted or scattered by the volume and attenuated by absorption [G]. The standard front-to-back compositing equation updates these accumulators for each sample $i$ from front to back:
$$
C_{acc}^{(i)} = C_{acc}^{(i-1)} + (1 - \alpha_{acc}^{(i-1)}) (\alpha_i \Delta s) C_i
$$
$$
\alpha_{acc}^{(i)} = \alpha_{acc}^{(i-1)} + (1 - \alpha_{acc}^{(i-1)}) (\alpha_i \Delta s)
$$
where $C_{acc}^{(0)} = 0$ and $\alpha_{acc}^{(0)} = 0$ [G]. The term $(1 - \alpha_{acc}^{(i-1)})$ represents the transmittance, i.e., the fraction of light reaching sample $i$ from the camera side [G]. $\Delta s$ is the step size (distance between samples).

In iterative form using transmittance $T = 1 - \alpha_{acc}$:
$$
\begin{aligned}
C_{final} &\leftarrow C_{final} + c_i \cdot (\alpha_i \Delta s) \cdot T \\
T &\leftarrow T \cdot (1 - \alpha_i \Delta s)
\end{aligned}
$$
Where $T$ is initialized to $1.0$ and represents the accumulated transparency $\prod (1-\alpha_j \Delta s)$ [G].

The final pixel color is often composited over a background color $C_{bg}$ using $C_{final} = C_{acc} + (1 - \alpha_{acc}) C_{bg}$ [G].

Early ray termination is a common optimization where the loop breaks if $\alpha_{acc}$ exceeds a threshold (e.g., 1.0), as further samples contribute negligibly to the color [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compositing_loop(samples, background_color, step=1.0):
    """
    Standard front-to-back compositing loop shared by the family.
    samples: list of (color: list[float], opacity_per_unit: float) sorted front-to-back.
    background_color: list[float] for the scene background.
    step: float, distance between consecutive samples.
    """
    C_acc = [0.0, 0.0, 0.0]
    alpha_acc = 0.0
    
    for c_i, alpha_i in samples:
        opacity = alpha_i * step
        transmittance = 1.0 - alpha_acc
        C_acc = [C_acc[j] + transmittance * opacity * c_i[j] for j in range(3)]
        alpha_acc = alpha_acc + transmittance * opacity
        
        # Early ray termination
        if alpha_acc >= 1.0:
            break
            
    # Composite over background
    return [C_acc[j] + (1.0 - alpha_acc) * background_color[j] for j in range(3)]
```

## Subtopics

### [Pre-Integration Lookup](2854-pre-integration-lookup.md)
A technique that replaces iterative per-sample accumulation with a single texture fetch from a pre-computed table, assuming linear data evolution within a slab. It sets itself apart from standard ray casting by moving integration to pre-computation, and from [Simplified Pre-integration](6186-simplified-pre-integration.md) by accounting for color attenuation. Choose it when performance is critical and slab thickness is small.

### [Binary Swap Compositing](3264-binary-swap-compositing.md)
A parallel image compositing scheme for distributed-memory rendering that merges sub-images using a hierarchical binary tree structure. It sets itself apart from naive binary compositing by ensuring every processor participates in all stages, preventing idle time. Choose it for large-scale distributed volume rendering.

### [Screen-space Post-processing](3621-screen-space-post-processing.md)
A full-screen rendering stage that applies effects like bloom, vignette, and blur to the final display image. It sets itself apart from direct volume compositing by operating entirely in screen space on the final image, allowing complex aesthetic effects without modifying the ray traversal. Choose it for final image enhancement.

### [Layered SDF Compositing](3641-layered-sdf-compositing.md)
Composites a fixed number of discrete SDF glyph layers (1, 2, or 4) using specific pre-multiplied alpha blending logic. It sets itself apart from standard ray casting by explicitly managing a fixed number of discrete layers. Choose it for rendering text or UI elements over volumes.

### [Reconstruction and Compositing Techniques](4646-reconstruction-and-compositing-techniques.md)
Defines the fundamental front-to-back optical accumulation model upon which specialized optimizations are built [G]. It sets itself apart by establishing the mathematical framework for projecting 3D data onto 2D. Choose it as the baseline for custom compositing pipelines.

### [Lighting-Specific Compositing](5940-lighting-specific-compositing.md)
Integrates illumination models (in-scattering, shading) directly into the compositing loop to preserve depth coherence for lighting interactions [G]. It sets itself apart from standard direct volume ray casting by modifying color and opacity terms before accumulation. Choose it for physically accurate or visually rich rendering.

### [Layer-Centric Volume Rendering Framework](6994-layer-centric-volume-rendering-framework.md)
Constructs the image by compositing multiple distinct renderings (layers) using a rich set of 2D operators. It sets itself apart from traditional single-pass rendering by segmenting the workflow into rendering and compositing phases. Choose it for interactive applications requiring flexible layer management.

### [MAB Compositing with Gaze-Contingent Blending](8211-mab-compositing-with-gaze-contingent-blending.md)
Blends multiple resolution levels from a Multi-Anchor Buffer based on gaze distance to optimize VR performance. It sets itself apart from fixed-resolution ray casting by dynamically adjusting resolution distribution. Choose it for immersive VR volume rendering to prevent cybersickness.

### [Multi-view image blending](9831-multi-view-image-blending.md)
Reduces artifacts by combining images from multiple viewpoints, requiring at least three textures. It sets itself apart from single-texture approaches by trading increased rendering cost for improved visual fidelity across viewpoints. Choose it when ghosting and transparency variation are problematic.

### [Dynamic Job-Scheduling for Grid Volume Rendering](10585-dynamic-job-scheduling-for-grid-volume-rendering.md)
Determines processing order of sub-volumes based on real-time visibility using obstacle-flags. It sets itself apart from static sequential scheduling by allowing fast agents to process newly visible sub-volumes immediately. Choose it for heterogeneous grid computing environments.

### [HardSoftRas Blending](10747-hardsoftras-blending.md)
Distinguishes edge and non-edge pixels to balance anti-aliasing with texture sharpness in differentiable rendering. It sets itself apart from SoftRas by retaining frontal color for non-edges while applying weighted averaging for edges. Choose it for differentiable rendering pipelines requiring sharp silhouettes.

### [Alternative Compositing Methods](22574-alternative-compositing-methods.md)
Provides non-integral statistical projections (MinIP, MIP, SSD) for feature isolation rather than photorealistic appearance. It sets itself apart from standard optical compositing by extracting scalar statistics instead of simulating light transport. Choose it for medical imaging or material feature extraction.

### Frame Buffer Copy / Blit
A pass that simply copies the current frame to the output, acting as a simple integration or blit step for the LAO renderer [S3, unofficial].
1. Sample frame buffer: `oColor = texture(uFrame, vPosition);` [S3, unofficial].

### Virtual Dimension Expansion for Compositing
A post-processing step where partial images rendered from blocks of different resolutions are expanded to a common 'virtual dimension' (the highest resolution dimension of the block) before compositing [S4, unofficial].
1. Determine the virtual dimensions for each block [S4, unofficial].
2. Render the block at its assigned resolution (e.g., Medium: Hx/2, Hy/2, Hz/2) [S4, unofficial].
3. Expand the partial image to the virtual dimensions via interpolation or replication [S4, unofficial].
Parameter: Virtual Dimension Selection can be set to the dimension of the largest subimage or fixed to the global high-resolution block size [S4, unofficial].

### Voronoi Painter's Algorithm Compositing
A rendering compositing strategy where the scene is rendered part-by-part (one Voronoi cell at a time) and composited back-to-front [S5]. It sets itself apart from standard Painter's Algorithm by relying on the proof that Voronoi cells admit a partial ordering compatible with occlusion [S5].
1. Define partial ordering on Voronoi cells based on distance from camera $Q$ to Voronoi sites $P$: $V_{P'} <_Q V_P$ iff $d(P', Q) < d(P, Q)$ [S5].
2. Render each Voronoi cell independently [S5].
3. Composite the rendered cell images in the order defined by $<_Q$ (back-to-front) [S5].
Formula: $V_{P'} <_Q V_P$ if and only if $d(P', Q) < d(P, Q)$ [S5].
Comparison: Standard Painter's Algorithm fails on cyclic occlusion graphs. Voronoi Painter's is always compatible because the distance-to-camera ordering is a strict partial order [S5].

### Hybrid Compositing (Radix-k)
Hybrid methods like Radix-k combine direct send and binary swap approaches depending on the problem setting, adaptively running one or the other based on criteria [S6, unofficial].

### Fabric Compositing
A compositing pass that creates an initial fabric-like texture by combining advected noise fields, silhouette data, and lighting [S7, book]. Pixels not part of the geometry are discarded using the depth buffer [S7, book].
Formula: Color channels after $k$ iterations:
$$ R(x,y) = \frac{r \cdot f_{\lambda_2}(x,y)}{8 \cdot f_{\lambda_1}^2(x,y)} + e_{x,y} + \text{light}(\mathcal{L}_{x,y}) $$
$$ G(x,y) = \frac{(1-r) \cdot f_{\lambda_1}(x,y)}{8 \cdot f_{\lambda_2}^2(x,y)} + e_{x,y} + \text{light}(\mathcal{L}_{x,y}) $$
$$ B(x,y) = e_{x,y} + \text{light}(\mathcal{L}_{x,y}) $$
Here $f_{\lambda_1}$ and $f_{\lambda_2}$ are the advected fields $p_{\lambda_1}^k$ and $p_{\lambda_2}^k$. $e_{x,y}$ is the silhouette image. $r$ blends between tensor directions. Squaring the denominator emphasizes differences [S7, book].
Parameter: Blend factor $r$ blends between the two chosen tensor directions [S7, book]. Parameter: Lighting function `light` manipulates intensity without affecting base color; Blinn-Phong shading is mentioned as providing depth cues [S7, book].

## Background
The concept of compositing in volume rendering originated with the standard front-to-back accumulation model, which simulates light transport via integration [G]. The VolumePro system introduced support for additional blending modes such as Minimum Intensity and Maximum Intensity blending alongside standard alpha blending [S1, unofficial]. The KTH course materials further categorized these into Accumulate (standard), First Hit (isosurface rendering), Averaging (X-ray-like), and Maximum Intensity Projection (MIP) [S2, unofficial]. MIP is notably used to extract vessel structures in magnetic resonance angiograms [S2, unofficial].

## Sources
[S1] The VolumePro Real-Time Ray-Casting System, https://www.merl.com/publications/docs/TR99-19.pdf, fetched 2026-10-26 (unofficial)
[S2] PDF Direct Volume Rendering - KTH, https://www.kth.se/social/files/565e35dff27654457fb84363/08_VolumeRendering.pdf, fetched 2026-10-27 (unofficial)
[S3] terier/vpt, https://github.com/terier/vpt, fetched 2026-10-26 (unofficial)
[S4] Volume visualization of time-varying data using parallel, multiresolution and adaptive-resolution techniques, https://scholars.unh.edu/cgi/viewcontent.cgi?article=1245&context=thesis, fetched 2026-10-27 (unofficial)
[S5] DeRF: Decomposed Radiance Fields, https://doi.org/10.1109/cvpr46437.2021.01393, fetched 2026-10-26
[S6] Volume Visualization and Compositing on Large-Scale Displays Using Handheld Touchscreen Interaction, https://doi.org/10.25781/kaust-d5m7l, fetched 2026-10-26 (unofficial)
[S7] Fabric-Like Visualization of Tensor Field Data on Arbitrary Surfaces in Image Space, https://doi.org/10.1007/978-3-642-27343-8_4, fetched 2026-10-27 (book)
