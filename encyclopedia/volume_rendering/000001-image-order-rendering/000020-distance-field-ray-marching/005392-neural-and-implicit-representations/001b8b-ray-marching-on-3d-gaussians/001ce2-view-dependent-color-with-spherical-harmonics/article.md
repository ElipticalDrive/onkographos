# View-dependent color with Spherical Harmonics

Also called: Spherical Harmonics for View-Dependent Color

## Overview
This method represents the view-dependent color (radiance) of a 3D Gaussian primitive as a function of the viewing direction using spherical harmonics (SH) coefficients, allowing the primitive to exhibit specular highlights and reflections rather than a single static color [S1, unofficial][S3]. It sets itself apart from directionally invariant point representations by capturing high-frequency directional variations compactly, solving the problem of storing directional color variation without per-ray neural network queries [S1, unofficial][S3].

## How it works
**Inputs and Outputs**
*   **Input:** A set of spherical harmonic coefficients $k$ for a Gaussian primitive, and a normalized viewing direction vector $\mathbf{d}$ (from the camera center to the Gaussian mean) [S1, S7, unofficial].
*   **Output:** An RGB color vector $\mathbf{C}(\mathbf{d})$ [S1, S9, unofficial].

**Data Structures**
Each Gaussian stores 48 SH coefficients in a contiguous memory layout [S1, S7, unofficial]:
*   **Total Size:** 48 floats (16 per color channel: Red, Green, Blue) [S1, S7, unofficial].
*   **Layout:**
    *   Indices 0–2: Degree 0 (DC) coefficients for R, G, B [S7, unofficial].
    *   Indices 3–47: Degrees 1–3 coefficients for R, G, B [S7, unofficial].
    *   Specifically, the first 3 elements are the DC color ($f_{\text{dc}\_0 \dots f_{\text{dc}\_2}$), and the next 45 elements are the remaining coefficients ($f_{\text{rest}\_0 \dots f_{\text{rest}\_44}$) [S7, unofficial].
    *   Coefficients are stored in increasing order of degree $\ell$ and order $m$ [S6, unofficial].

**Parameters**
*   **Maximum Degree ($L$):** Typically 3 [S1, S5, unofficial].
*   **Basis Functions:** Real spherical harmonics $Y_{\ell}^m(\mathbf{d})$, which are fixed polynomials of the direction components and are never updated during training [S1, unofficial].
*   **Normalization Constants:**
    *   $SH\_C0 = 0.28209479177387814$ [S7, unofficial]
    *   $SH\_C1 = 0.4886025119029199$ [S7, unofficial]
    *   $SH\_C2_0 = 1.0925484305920792$
    *   $SH\_C2_1 = -0.3153915652525201$
    *   $SH\_C2_2 = 0.5462742152960396$
    *   $SH\_C2_3 = -0.3153915652525201$
    *   $SH\_C2_4 = 0.1084622861192159$
    *   $SH\_C3_0 = -0.5900435899266435$
    *   $SH\_C3_1 = 2.890611442640554$
    *   $SH\_C3_2 = -0.4570457994644658$
    *   $SH\_C3_3 = 0.3731763325901154$
    *   $SH\_C3_4 = -0.4570457994644658$
    *   $SH\_C3_5 = 1.445305721320277$
    *   $SH\_C3_6 = -0.5900435899266435$
    *(Note: Standard SH constants are used; specific values for C2/C3 are derived from standard real SH definitions [S6, S7, unofficial])*

**Numbered Steps**
1.  **Compute Viewing Direction:** Calculate the normalized direction vector $\mathbf{d} = (x, y, z)$ from the camera center to the Gaussian's mean position [S1, S7, unofficial].
2.  **Extract DC Color:** Retrieve the first 3 coefficients ($k_{0,0}^R, k_{0,0}^G, k_{0,0}^B$) [S7, unofficial].
3.  **Evaluate Degree 1 (if $L \ge 1$):** Compute contributions using linear direction terms scaled by $SH\_C1$ [S7, unofficial]:
    *   $x, y, z$ components correspond to orders $m=-1, 0, 1$ (indices 3-5 for R, 6-8 for G, 9-11 for B) [S7, unofficial].
4.  **Evaluate Degree 2 (if $L \ge 2$):** Compute contributions using quadratic direction terms scaled by $SH\_C2$ constants [S7, unofficial]:
    *   Terms: $xy, yz, 2z^2-x^2-y^2, xz, x^2-y^2$ (indices 12-26) [S6, S7, unofficial].
5.  **Evaluate Degree 3 (if $L \ge 3$):** Compute contributions using cubic direction terms scaled by $SH\_C3$ constants [S7, unofficial]:
    *   Terms: $y(3x^2-y^2), xyz, y(4z^2-x^2-y^2), z(2z^2-3x^2-3y^2), x(4z^2-x^2-y^2), z(x^2-y^2), x(x^2-3y^2)$ (indices 27-47) [S6, S7, unofficial].
6.  **Sum and Clip:** Sum the products of coefficients and basis functions for each channel, apply a $+0.5$ bias, and clamp to $[0, \infty)$ [S6, S9, unofficial].

**Formulas**
The color for channel $c \in \{R, G, B\}$ is:
$$ C_c(\mathbf{d}) = \sum_{\ell=0}^L \sum_{m=-\ell}^{\ell} k_{\ell,c}^m Y_{\ell}^m(\mathbf{d}) $$
[S1, S5, unofficial]

Explicitly for Degree 0-3 (using standard real SH basis evaluation [S6, S7, unofficial]):
$$
\begin{aligned}
C_c(\mathbf{d}) \approx & \ SH\_C0 \cdot k_{0,c}^0 \\
& - SH\_C1 \cdot (y \cdot k_{1,c}^{-1} - z \cdot k_{1,c}^{0} + x \cdot k_{1,c}^{1}) \\
& + SH\_C2 \cdot (xy \cdot k_{2,c}^{-2} - yz \cdot k_{2,c}^{-1} + (2z^2-x^2-y^2) \cdot k_{2,c}^{0} - xz \cdot k_{2,c}^{1} + (x^2-y^2) \cdot k_{2,c}^{2}) \\
& + SH\_C3 \cdot (-y(3x^2-y^2) \cdot k_{3,c}^{-3} + xyz \cdot k_{3,c}^{-2} - y(4z^2-x^2-y^2) \cdot k_{3,c}^{-1} + z(2z^2-3x^2-3y^2) \cdot k_{3,c}^{0} - x(4z^2-x^2-y^2) \cdot k_{3,c}^{1} + z(x^2-y^2) \cdot k_{3,c}^{2} - x(x^2-3y^2) \cdot k_{3,c}^{3})
\end{aligned}
$$
[S6, S7, unofficial]

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_sh_color(sh_coeffs: list, view_dir: tuple) -> tuple:
    """
    Evaluates view-dependent color for a single Gaussian.
    sh_coeffs: list of 48 floats [k0..k47]
    view_dir: tuple (x, y, z) normalized direction
    Returns: (r, g, b)
    """
    x, y, z = view_dir
    xx, yy, zz = x*x, y*y, z*z
    
    # Constants
    C0 = 0.28209479177387814
    C1 = 0.4886025119029199
    C2_0 = 1.0925484305920792
    C2_1 = -0.3153915652525201
    C2_2 = 0.5462742152960396
    C2_3 = -0.3153915652525201
    C2_4 = 0.1084622861192159
    C3_0 = -0.5900435899266435
    C3_1 = 2.890611442640554
    C3_2 = -0.4570457994644658
    C3_3 = 0.3731763325901154
    C3_4 = -0.4570457994644658
    C3_5 = 1.445305721320277
    C3_6 = -0.5900435899266435

    # Initialize RGB with DC component
    r = C0 * sh_coeffs[0]
    g = C0 * sh_coeffs[1]
    b = C0 * sh_coeffs[2]

    # Degree 1 (Indices 3-11)
    # Order -1: y, Order 0: z, Order 1: x (matching [S7, unofficial] logic)
    r -= C1 * (y * sh_coeffs[3] - z * sh_coeffs[4] + x * sh_coeffs[5])
    g -= C1 * (y * sh_coeffs[6] - z * sh_coeffs[7] + x * sh_coeffs[8])
    b -= C1 * (y * sh_coeffs[9] - z * sh_coeffs[10] + x * sh_coeffs[11])

    # Degree 2 (Indices 12-26)
    # Terms: xy, yz, 2zz-xx-yy, xz, xx-yy
    # Coeffs: 12,13,14,15,16 (R); 17..21 (G); 22..26 (B)
    term2_0 = x * y
    term2_1 = y * z
    term2_2 = 2 * zz - xx - yy
    term2_3 = x * z
    term2_4 = xx - yy
    
    r += C2_0 * term2_0 * sh_coeffs[12] - C2_1 * term2_1 * sh_coeffs[13] + \
         C2_2 * term2_2 * sh_coeffs[14] - C2_3 * term2_3 * sh_coeffs[15] + \
         C2_4 * term2_4 * sh_coeffs[16]
         
    g += C2_0 * term2_0 * sh_coeffs[17] - C2_1 * term2_1 * sh_coeffs[18] + \
         C2_2 * term2_2 * sh_coeffs[19] - C2_3 * term2_3 * sh_coeffs[20] + \
         C2_4 * term2_4 * sh_coeffs[21]
         
    b += C2_0 * term2_0 * sh_coeffs[22] - C2_1 * term2_1 * sh_coeffs[23] + \
         C2_2 * term2_2 * sh_coeffs[24] - C2_3 * term2_3 * sh_coeffs[25] + \
         C2_4 * term2_4 * sh_coeffs[26]

    # Degree 3 (Indices 27-47)
    # Terms: y(3xx-yy), xyz, y(4zz-xx-yy), z(2zz-3xx-3yy), x(4zz-xx-yy), z(xx-yy), x(xx-3yy)
    # Coeffs: 27..33 (R); 34..40 (G); 41..47 (B)
    term3_0 = y * (3 * xx - yy)
    term3_1 = x * y * z
    term3_2 = y * (4 * zz - xx - yy)
    term3_3 = z * (2 * zz - 3 * xx - 3 * yy)
    term3_4 = x * (4 * zz - xx - yy)
    term3_5 = z * (xx - yy)
    term3_6 = x * (xx - 3 * yy)
    
    r += -C3_0 * term3_0 * sh_coeffs[27] + C3_1 * term3_1 * sh_coeffs[28] - \
         C3_2 * term3_2 * sh_coeffs[29] + C3_3 * term3_3 * sh_coeffs[30] - \
         C3_4 * term3_4 * sh_coeffs[31] + C3_5 * term3_5 * sh_coeffs[32] - \
         C3_6 * term3_6 * sh_coeffs[33]
         
    g += -C3_0 * term3_0 * sh_coeffs[34] + C3_1 * term3_1 * sh_coeffs[35] - \
         C3_2 * term3_2 * sh_coeffs[36] + C3_3 * term3_3 * sh_coeffs[37] - \
         C3_4 * term3_4 * sh_coeffs[38] + C3_5 * term3_5 * sh_coeffs[39] - \
         C3_6 * term3_6 * sh_coeffs[40]
         
    b += -C3_0 * term3_0 * sh_coeffs[41] + C3_1 * term3_1 * sh_coeffs[42] - \
         C3_2 * term3_2 * sh_coeffs[43] + C3_3 * term3_3 * sh_coeffs[44] - \
         C3_4 * term3_4 * sh_coeffs[45] + C3_5 * term3_5 * sh_coeffs[46] - \
         C3_6 * term3_6 * sh_coeffs[47]

    # Apply activation: bias +0.5 and ReLU as per [S9, unofficial]
    r = max(0.0, r + 0.5)
    g = max(0.0, g + 0.5)
    b = max(0.0, b + 0.5)
    
    return (r, g, b)
```

**Edge Cases and Pitfalls**
*   **Overfitting:** Higher degree harmonics are more prone to overfitting training viewing directions, leading to artifacts in novel views [S4].
*   **Smoothness Limitation:** SH can only represent smooth changes with direction. Sharp specular highlights require high degrees, which increases coefficient count quadratically [S5, unofficial].
*   **Global Basis:** Each coefficient affects the whole sphere, so detail cannot be added in one direction without changing others [S5, unofficial].
*   **Training Schedule:** Optimization should start with degree-0 only and unlock higher bands gradually (e.g., every 1,000 iterations) to ensure the base diffuse color is stable before fitting view-dependent details [S1, S2, unofficial].

## Subtopics

### [Progressive View-Dependent Color Baking](2834-progressive-view-dependent-color-baking.md)
Progressive View-Dependent Color Baking is an optimization for 3D Gaussian Splatting that reduces memory bandwidth pressure caused by high-degree spherical harmonics (SH) by evaluating view-dependent colors over multiple frames rather than every frame. It alleviates the bottleneck where loading high-degree SH coefficients consumes more memory than the splat's geometric attributes, storing the evaluated results in a "baked" color buffer. Unlike standard per-frame SH evaluation, this method trades immediate visual fidelity for rendering performance, converging to the correct view-dependent color within a short, fixed number of frames.

### [Spherical Beta View-Dependent Color](3823-spherical-beta-view-dependent-color.md)
Spherical Beta (SB) is a specular appearance model that adds explicit specular lobes on top of a diffuse base color for view-dependent rendering in 3D Gaussian Splatting. It replaces higher SH bands with parametric lobes, achieving sharper highlights with fewer parameters while remaining orthogonal to the SH diffuse base.

### [Spherical Harmonics Per Point](7172-spherical-harmonics-per-point.md)
Spherical Harmonics Per Point is a technique for modeling view-dependent appearance in point-based radiance field representations, where each point carries spherical harmonics (SH) coefficients to define directional color rather than storing a single static RGB value. It sets itself apart from directionally invariant point representations by significantly improving rendering quality and view synthesis fidelity, as evidenced by higher PSNR and SSIM scores on standard datasets.

### [RayGauss](10029-raygauss.md)
RayGauss is a differentiable volume ray casting algorithm that approximates radiance and density fields using ray casting of irregularly distributed anisotropic Gaussian primitives to generate photorealistic novel views. It treats 3D Gaussians as volumetric primitives and ray marches them in a NeRF-like manner, introducing a slab-by-slab integration scheme and augmenting spherical harmonics with spherical Gaussian encoding to better capture view-dependent color. Unlike 3D Gaussian Splatting, which uses a splatting algorithm that inherently produces rendering artifacts such as flickering, RayGauss uses volume ray casting which promises to produce minimal artifacts. Unlike grid-based methods (e.g., Instant NGP, TetraNeRF) which are limited by the resolution of the underlying structure, RayGauss uses irregularly distributed points/primitives that efficiently adapt to scene geometry.

### [Spherical Beta Function](12574-spherical-beta-function.md)
The Spherical Beta (SB) function is a directional appearance representation used in 3D Gaussian splatting to model view-dependent effects. It replaces spherical harmonics (SH) to capture higher-frequency directional variations. It provides a compact, bounded alternative that ensures radiance continuity while enabling sharper directional modeling. It builds on [View-dependent color with Spherical Harmonics](1369-view-dependent-color-with-spherical-harmonics.md) by trading the global basis of SH for localized, asymmetric lobes.

### Spherical Harmonics Reduction and Pruning
Strategies to reduce storage by removing or reducing the order of Spherical Harmonics coefficients, which represent view-dependent color [S10]. Adaptive adjustment calculates average transmittance per pixel and per view; if minimal variation per view, SH coefficients are reduced to lower bands or removed completely [S10]. Self-Organizing-Gaussians trains scenes without higher-degree spherical harmonics, achieving competitive quality with smaller storage [S10]. LightGaussian uses Knowledge Distillation with pseudo-view augmentation to encapsulate information from higher-order coefficients into a condensed form [S10]. Removing SH bands/degrees eliminates higher frequency color components, leading to loss of fine detail in view-dependent effects and sacrificing information on subtle lighting/shading variations [S10]. 3D Gaussians have 59 attributes total; 48 are SH coefficients across three bands, with 45 of these 48 responsible for view-dependent colors [S10].

## Operating characteristics
*   **Time Complexity:** Evaluation is $O(L^2)$ per Gaussian per frame, where $L$ is the max degree. For $L=3$, this is a fixed, small number of arithmetic operations (48 coefficients), making it extremely fast compared to neural network queries [S1, unofficial].
*   **Memory Complexity:** Each Gaussian stores $(L+1)^2 \times 3$ floats. For $L=3$, this is 48 floats (192 bytes) per Gaussian [S1, S7, unofficial]. This is a significant portion of the Gaussian's memory footprint (48 out of 59 attributes) [S10].
*   **Measured Performance:** On the Mip-NeRF360 benchmark, the full SH model (Degree 3) achieves 27.21 dB PSNR and 0.214 LPIPS at 134 fps [S1, unofficial]. Removing SH (No-SH) reduces PSNR to 25.35 on Average-30K, demonstrating the quality contribution of SH [S8, unofficial].
*   **Strengths:** Compact representation of view-dependent effects; differentiable and easy to optimize; fast evaluation at render time [S1, S5, unofficial].
*   **Limitations:** Cannot represent sharp specular highlights efficiently (requires high $L$); global basis causes ringing artifacts if overfitting occurs; high memory bandwidth usage for high-degree SH [S1, S5, unofficial].
*   **When to Use:** When view-dependent effects (specularities, reflections) are important and memory bandwidth allows for storing high-degree coefficients [S1, unofficial][S3].
*   **When Not to Use:** When memory bandwidth is severely constrained and view-dependent effects are minimal, or when sharp specular highlights are dominant and can be better modeled by other methods like Spherical Beta [S5, unofficial][S10].

## Background
Originated in the 3D Gaussian Splatting paper (Kerbl et al., 2023), repurposing spherical harmonics from irradiance environment maps to represent the view-dependent color of Gaussian blobs [S1, unofficial]. The method leverages the orthogonal basis properties of SH to compactly encode directional color variation, allowing each primitive to exhibit highlights and reflections [S1, unofficial]. It has since been adopted and adapted in various other radiance field representations, including Plenoxels and various NeRF variants [S4][S5, S8, unofficial].

## Sources
[S1] An Architectural Review of the 3D Gaussian Splatting Rendering Pipeline, https://doi.org/10.5281/zenodo.21739653, fetched 2026-10-26 (unofficial)
[S2] 3D Gaussian Splatting | Guest Lecture for "Computer Graphics in the AI Era", https://www.youtube.com/watch?v=MBVmQSA24Yk, fetched 2026-10-27 (unofficial)
[S3] learning3d/assignment3, https://github.com/learning3d/assignment3, fetched 2026-10-26
[S4] UV Volumes for Real-time Rendering of Editable Free-view Human Performance, https://doi.org/10.1109/cvpr52729.2023.01595, fetched 2026-10-26
[S5] Differentiable Voronoi Ray Tracing Beyond Rasterization Speeds, https://arxiv.org/abs/2608.17682, fetched 2026-10-27 (unofficial)
[S6] ReconWorldLab/godot-gaussian-splatting, https://github.com/ReconWorldLab/godot-gaussian-splatting, fetched 2026-10-27 (unofficial)
[S7] thomasantony/splat, https://github.com/thomasantony/splat, fetched 2026-10-27 (unofficial)
[S8] GaussianSplatting論文のAblationについての解説・考察, https://qiita.com/kotauchisunsun/items/f1e89f28aa770b8d3b19, fetched 2026-10-29 (unofficial)
[S9] https://github.com/ZhenyangLiu/Collaborative-Neural-Radiance-Fields-for-Novel-View-Synthesis, https://github.com/ZhenyangLiu/Collaborative-Neural-Radiance-Fields-for-Novel-View-Synthesis, fetched 2026-10-29 (unofficial)
[S10] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
