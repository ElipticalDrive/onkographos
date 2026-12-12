# EWA Splatting

Also called: Elliptical Weighted Average Splatting, EWA Resampling, Zwicker EWA splatting

## Overview
EWA Splatting is a high-quality, aliasing-free volume rendering technique that projects 3D volumetric data onto the 2D image plane using elliptical Gaussian kernels [S2][S9, unofficial]. It solves the aliasing artifacts and visual holes inherent in basic splatting by replacing the standard footprint function with a band-limited resampling filter that combines a reconstruction kernel with a low-pass filter [S1, unofficial][S2]. Unlike basic splatting, which assumes non-overlapping kernels and produces gaps, EWA splatting assigns elliptical Gaussian reconstruction kernels to splats, guaranteeing watertight rendering without holes [S2][S8]. It sets itself apart from its siblings by providing the highest visual quality among splatting methods through rigorous anti-aliasing, at the cost of higher computational complexity compared to simpler isotropic splatting [S5, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of volume particles (voxels), each defined by a center position $\mathbf{t}_k$ in object space, a 3x3 variance matrix $\mathbf{V}_k$ defining the shape of the elliptical Gaussian reconstruction kernel, an opacity coefficient $g_k$, and an emission color $c_{\lambda k}$ [S6, unofficial][S13, unofficial].
*   **Output:** A 2D image where each pixel contains the accumulated color and opacity [S6, unofficial].

**Data Structures:**
*   **Particle:** Struct containing `center` (3D vector), `variance` (3x3 matrix), `opacity` (float), `color` (3D vector) [S6, unofficial].
*   **Resampling Filter:** Defined by a 2x2 variance matrix $\hat{\mathbf{V}}_k$ and a 2D mean $\mathbf{x}_k$ in screen space [S6, unofficial][S14].

**Numbered Steps:**

1.  **Object to Camera Space Transformation:** Transform the particle center $\mathbf{t}_k$ and variance matrix $\mathbf{V}_k$ from object space to camera space. The camera space origin is at the center of projection, and the image plane is at $u_2 = 1$ [S6, unofficial]. Compute camera coordinates $\mathbf{u}_k = \mathbf{W}\mathbf{t}_k + \mathbf{d}$, where $\mathbf{W}$ is the rotational part of the viewing transformation and $\mathbf{d}$ is the translation [S6, unofficial][S14]. Transform the variance matrix: $\mathbf{V}'_k = \mathbf{W}\mathbf{V}_k \mathbf{W}^T$ [S9, unofficial].
2.  **Ray Space Transformation and Jacobian Calculation:** Map the camera space coordinates to ray space to facilitate analytical integration along viewing rays. This involves a local affine approximation of the projective transformation using the Jacobian matrix $\mathbf{J}_{\mathbf{u}_k}$ [S6, unofficial][S14]. Compute the Jacobian $\mathbf{J}_{\mathbf{u}_k}$ at $\mathbf{u}_k = (u_{k_0}, u_{k_1}, u_{k_2})^T$:
    $$
    \mathbf{J}_{\mathbf{u}_k} = \begin{pmatrix} \frac{1}{u_{k_2}} & 0 & -\frac{u_{k_0}}{u_{k_2}^2} \\ 0 & \frac{1}{u_{k_2}} & -\frac{u_{k_1}}{u_{k_2}^2} \\ \frac{u_{k_0}}{\|\mathbf{u}_k\|} & \frac{u_{k_1}}{\|\mathbf{u}_k\|} & \frac{u_{k_2}}{\|\mathbf{u}_k\|} \end{pmatrix}
    $$
    where $\|\mathbf{u}_k\| = \sqrt{u_{k_0}^2 + u_{k_1}^2 + u_{k_2}^2}$ [S6, unofficial][S17, unofficial]. Transform the variance matrix to ray space: $\mathbf{V}_k = \mathbf{J}_{\mathbf{u}_k} \mathbf{V}'_k \mathbf{J}_{\mathbf{u}_k}^T$ [S17, unofficial].
3.  **Screen Space Projection:** Project the particle center to 2D screen coordinates $\hat{\mathbf{x}}_k = (x_{k_0}, x_{k_1})^T$ by performing perspective division on the camera coordinates: $x_{k_0} = u_{k_0}/u_{k_2}$, $x_{k_1} = u_{k_1}/u_{k_2}$ [S11, unofficial][S17, unofficial].
4.  **Compute the Resampling Filter (Footprint Function):** The core of EWA splatting is the derivation of the aliasing-free footprint function $\rho_k(\mathbf{x})$. This is obtained by integrating the 3D Gaussian reconstruction kernel along the viewing ray (ray space $x_2$ direction) and convolving the result with a 2D Gaussian low-pass filter $\mathcal{G}_{\mathbf{V}_h}$ [S6, unofficial][S14]. Extract the 2x2 variance matrix $\hat{\mathbf{V}}_k$ from the 3x3 ray-space variance matrix $\mathbf{V}_k$ by skipping the third row and column [S14][S21, unofficial]. Define the low-pass filter variance $\mathbf{V}_h$, typically the identity matrix $\mathbf{I}$ or scaled to match the pixel sampling rate [S6, unofficial][S14]. Compute the combined inverse covariance matrix $\mathbf{M}_k = (\hat{\mathbf{V}}_k + \mathbf{V}_h)^{-1}$ [S14]. The EWA volume resampling filter is a 2D Gaussian:
    $$
    \rho_k(\mathbf{x}) = \frac{1}{2\pi |\mathbf{J}_{\mathbf{u}_k}^{-1}| |\mathbf{W}^{-1}| |\hat{\mathbf{V}}_k + \mathbf{V}_h|^{\frac{1}{2}}} e^{-\frac{1}{2} (\mathbf{x} - \mathbf{x}_k)^T \mathbf{M}_k (\mathbf{x} - \mathbf{x}_k)}
    $$
    [S6, unofficial][S14]. The normalization factor includes the determinants of the Jacobian and viewing transformation inverses to preserve the integral of the extinction coefficient [S6, unofficial].
5.  **Rasterization and Accumulation:** Determine the bounding box of the elliptical footprint $\rho_k$ in screen space. The support is typically truncated where the exponent exceeds a threshold (e.g., $(\mathbf{x} - \mathbf{x}_k)^T \mathbf{M}_k (\mathbf{x} - \mathbf{x}_k) \leq r^2$ with $r \approx 3$) [S14]. Rasterize the footprint. For each pixel (fragment) within the bounding box, evaluate $\rho_k(\mathbf{x})$ [S11, unofficial]. Accumulate the contribution to the image buffer. Assuming the low albedo approximation and front-to-back ordering, the color $I_\lambda$ and opacity are accumulated. The simplified accumulation for a pixel $\hat{\mathbf{x}}$ considering particles $k$ ordered front-to-back is:
    $$
    I_\lambda(\hat{\mathbf{x}}) = \sum_k c_{\lambda k} g_k \rho_k(\hat{\mathbf{x}}) \prod_{j=0}^{k-1} (1 - g_j \rho_j(\hat{\mathbf{x}}))
    $$
    [S9, unofficial][S11, unofficial]. In many implementations, self-occlusion is ignored or approximated, and the product term is simplified or handled via standard alpha blending if the kernels are assumed non-overlapping in the final accumulation step for performance [S9, unofficial][S22, unofficial]. However, the rigorous EWA formulation accounts for the extinction along the ray [S9, unofficial].

**Parameters:**
*   **Cutoff Radius ($r$):** Typically $1 \leq r \leq 3$ for the Gaussian support truncation [S14].
*   **Low-pass Filter Variance ($\mathbf{V}_h$):** Often the identity matrix or scaled to the pixel size to satisfy the Nyquist criterion [S6, unofficial][S14].

**Edge Cases and Pitfalls:**
*   **Perspective Division Singularity:** If $u_{k_2} \approx 0$ (particle at the center of projection), the Jacobian and screen coordinates become undefined. Particles behind the camera ($u_{k_2} < 0$) must be discarded [G].
*   **Precision:** The calculation of the Jacobian involves division by $u_{k_2}$ and $u_{k_2}^2$. Near the image plane boundary or center of projection, floating-point precision errors can distort the footprint shape [G].
*   **Overlap Assumption:** The exact volume rendering equation assumes non-overlapping kernels for the simplified summation form. If kernels significantly overlap, the product term in the accumulation becomes complex. EWA splatting often assumes local support and minimal overlap or uses the low albedo approximation to simplify the attenuation [S9, unofficial][S22, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ewa_splatting(particles, W, d, image_width, image_height):
    """
    Renders volume particles using EWA Splatting.
    Args:
        particles: List of dicts with keys 'center' (3,), 'variance' (3,3), 'opacity' (float), 'color' (3,)
        W: 3x3 rotational viewing matrix
        d: 3D translation vector
        image_width: int
        image_height: int
    Returns:
        image: 2D list of shape (image_height, image_width, 3)
        opacity: 2D list of shape (image_height, image_width)
    """
    # Initialize buffers
    image = [[(0.0, 0.0, 0.0) for _ in range(image_width)] for _ in range(image_height)]
    opacity = [[0.0 for _ in range(image_width)] for _ in range(image_height)]
    
    # Low-pass filter variance (Identity matrix as per common practice)
    V_h = [[1.0, 0.0], [0.0, 1.0]]
    
    # Sort particles back-to-front by camera depth
    sorted_particles = []
    for p in particles:
        t_k = p['center']
        u_k = [
            W[0][0]*t_k[0] + W[0][1]*t_k[1] + W[0][2]*t_k[2] + d[0],
            W[1][0]*t_k[0] + W[1][1]*t_k[1] + W[1][2]*t_k[2] + d[1],
            W[2][0]*t_k[0] + W[2][1]*t_k[1] + W[2][2]*t_k[2] + d[2]
        ]
        if u_k[2] > 0:
            sorted_particles.append({'p': p, 'u2': u_k[2]})
    sorted_particles.sort(key=lambda x: x['u2'], reverse=True)
    
    for item in sorted_particles:
        p = item['p']
        t_k = p['center']
        V_obj = p['variance']
        g_k = p['opacity']
        c_k = p['color']
        
        # 1. Object to Camera Space
        u_k = [
            W[0][0]*t_k[0] + W[0][1]*t_k[1] + W[0][2]*t_k[2] + d[0],
            W[1][0]*t_k[0] + W[1][1]*t_k[1] + W[1][2]*t_k[2] + d[1],
            W[2][0]*t_k[0] + W[2][1]*t_k[1] + W[2][2]*t_k[2] + d[2]
        ]
        u0, u1, u2 = u_k
        
        # Transform variance matrix
        V_prime_k = [[0.0]*3 for _ in range(3)]
        for i in range(3):
            for j in range(3):
                for l in range(3):
                    V_prime_k[i][j] += W[i][l] * V_obj[l][j]
        for i in range(3):
            for j in range(3):
                val = 0.0
                for l in range(3):
                    val += V_prime_k[i][l] * W[j][l]
                V_prime_k[i][j] = val

        # 2. Jacobian
        norm_u = math.sqrt(u0**2 + u1**2 + u2**2)
        J = [
            [1.0/u2, 0.0, -u0/(u2**2)],
            [0.0, 1.0/u2, -u1/(u2**2)],
            [u0/norm_u, u1/norm_u, u2/norm_u]
        ]
        
        # 3. Ray Space Variance
        V_k = [[0.0]*3 for _ in range(3)]
        for i in range(3):
            for j in range(3):
                for l in range(3):
                    V_k[i][j] += J[i][l] * V_prime_k[l][j]
        for i in range(3):
            for j in range(3):
                val = 0.0
                for l in range(3):
                    val += V_k[i][l] * J[j][l]
                V_k[i][j] = val

        # 4. Screen Coordinates
        x_k = [u0/u2, u1/u2]
        
        # 5. Resampling Filter Parameters
        V_hat_k = [[V_k[0][0], V_k[0][1]], [V_k[1][0], V_k[1][1]]]
        
        V_combined = [[V_hat_k[0][0] + V_h[0][0], V_hat_k[0][1] + V_h[0][1]],
                      [V_hat_k[1][0] + V_h[1][0], V_hat_k[1][1] + V_h[1][1]]]
        
        det_V = V_combined[0][0] * V_combined[1][1] - V_combined[0][1] * V_combined[1][0]
        
        inv_det_V = 1.0 / det_V
        M_k = [[V_combined[1][1] * inv_det_V, -V_combined[0][1] * inv_det_V],
               [-V_combined[1][0] * inv_det_V, V_combined[0][0] * inv_det_V]]
        
        det_J = 1.0 / (u2**2 * norm_u)
        det_J_inv = abs(u2**2 * norm_u)
        
        norm_factor = 1.0 / (2.0 * math.pi * det_J_inv * math.sqrt(abs(det_V)))
        
        # Determine bounding box
        a, b, c = M_k[0][0], M_k[0][1], M_k[1][1]
        trace = a + c
        det_M = a*c - b*b
        discriminant = math.sqrt(trace**2 - 4*det_M)
        lambda1 = (trace + discriminant) / 2.0
        lambda2 = (trace - discriminant) / 2.0
        
        r_screen = 3.0
        semi_axes = [r_screen / math.sqrt(max(lambda1, 1e-8)), r_screen / math.sqrt(max(lambda2, 1e-8))]
        
        min_x = max(0, int(math.floor(x_k[0] - semi_axes[0])))
        max_x = min(image_width, int(math.ceil(x_k[0] + semi_axes[0])))
        min_y = max(0, int(math.floor(x_k[1] - semi_axes[1])))
        max_y = min(image_height, int(math.ceil(x_k[1] + semi_axes[1])))
        
        # Rasterize
        for y in range(min_y, max_y):
            for x in range(min_x, max_x):
                dx = x - x_k[0]
                dy = y - x_k[1]
                exponent = -0.5 * (M_k[0][0]*dx*dx + 2*M_k[0][1]*dx*dy + M_k[1][1]*dy*dy)
                if exponent > 0:
                    continue
                rho = norm_factor * math.exp(exponent)
                
                alpha = g_k * rho
                if alpha > 0:
                    current_color = image[y][x]
                    current_alpha = opacity[y][x]
                    
                    new_alpha = alpha + current_alpha * (1.0 - alpha)
                    if new_alpha > 0:
                        new_color = [
                            (c_k[0]*alpha + current_color[0]*current_alpha*(1.0-alpha)) / new_alpha,
                            (c_k[1]*alpha + current_color[1]*current_alpha*(1.0-alpha)) / new_alpha,
                            (c_k[2]*alpha + current_color[2]*current_alpha*(1.0-alpha)) / new_alpha
                        ]
                    else:
                        new_color = current_color
                        
                    image[y][x] = tuple(new_color)
                    opacity[y][x] = new_alpha

    return image, opacity
```

## Subtopics

### [Opacity-Thin-Side (OTS)](1155-opacity-thin-side-ots.md)
A parameterization scheme for EWA-based splatting that ensures robust gradient-descent optimization by dynamically scaling the learned weight $\theta$ such that the projected amplitude $a'$ equals $\theta$ when viewing the Gaussian along its thinnest side (shortest axis). It differs from standard EWA splatting, which preserves the integral of extinction (mass), and 3D Gaussian Splatting (3DGS), which preserves the 2D projected amplitude regardless of view, by preserving the 3D unbounded integral (view-independent mass) while ensuring the 2D projection behaves as an ordinary integral relative to the thinnest view.

### [OTS (EWA-Based Splatting)](1181-ots-ewa-based-splatting.md)
OTS (EWA-Based Splatting) is a volumetric rendering method that adapts the standard EWA splatting framework to correct primitive weights for perspective projection effects. It solves the problem of distorted integrals in the projected 2D Gaussian caused by perspective division, ensuring the extinction coefficient's integral is preserved. It differs from standard EWA splatting by explicitly multiplying the splat weight by the determinant of the projection Jacobian, and from 3D Gaussian Splatting (3DGS) by avoiding the first-order Taylor approximation for attenuation.

### [GPU-Accelerated Volume Splatting With Elliptical RBFs](1186-gpu-accelerated-volume-splatting-with-elliptical-rbfs.md)
This method renders scattered volumetric data represented as 3D ellipsoidal Radial Basis Functions (RBFs) using a post-shaded, kernel-centric approach. It extends high-quality image-aligned sheet-buffer splatting to irregular grids by slicing kernels into parallel, image-aligned density planes, rasterizing them as 2D footprints, and compositing them. Unlike fragment-centric methods that evaluate Gaussian functions per pixel, this technique leverages hard-wired GPU polygonal rasterization, achieving two orders of magnitude higher frame rates. It differs from its parent [EWA Splatting](1069-ewa-splatting.md) by supporting general ellipsoidal kernels and using a flat spatial decomposition with active cell lists rather than screen-aligned spherical impostors.

### [Ellipsoidal Kernel Splatting with Warped Slicing](1290-ellipsoidal-kernel-splatting-with-warped-slicing.md)
Ellipsoidal Kernel Splatting with Warped Slicing is a volume rendering technique that represents point samples as 3D ellipsoids and rasterizes them by slicing the ellipsoid into 2D polygons. It solves the problem of efficiently computing the intersection of general ellipsoids with screen-aligned slicing planes on GPU hardware, where direct analytical slicing requires expensive square roots and conditional statements. The method warps the slicing planes from screen space into the coordinate system of a unit sphere, allowing the use of hard-wired GPU texture mapping and blending on radially symmetric kernel slices. It differs from its parent [EWA Splatting](1069-ewa-splatting.md) by explicitly slicing the kernel into discrete polygons for incremental rasterization rather than rasterizing the entire projected footprint, and it avoids the pre-integrated slab approach of earlier image-aligned splatting by using point-sampled slices.

### [Perspective Correct Splat Rasterization with EWA Approximation](2095-perspective-correct-splat-rasterization-with-ewa-approximati.md)
This method is an improved splat rendering pipeline that combines a perspectively correct fast splat rasterization procedure with an approximation of the Elliptical Weighted Average (EWA) filter. It solves the problem of aliasing artifacts and visual holes in point-sampled geometry rendering, particularly when the model is viewed from flat angles or shifted from the viewing axis. Unlike its siblings, it uses an affine approximation to the projective mapping to ensure perspective-correct splat shapes without requiring per-point normals or complex anisotropic footprint calculations, trading exact band-limited footprints for a formulation that avoids holes and Moiré patterns. It builds on [EWA Splatting](1069-ewa-splatting.md) by replacing the standard EWA covariance computation with a faster, perspective-correct affine approximation.

### [Adaptive EWA Volume Splatting](2137-adaptive-ewa-volume-splatting.md)
Adaptive EWA Volume Splatting is a rendering technique that simplifies the computationally expensive Elliptical Weighted Average (EWA) resampling filter by classifying volume particles into three cases based on their distance from the viewpoint. It solves the problem of high computational cost in full EWA splatting while maintaining aliasing-free quality. Unlike full EWA splatting, which always computes the combined covariance of the reconstruction and low-pass filters, this method uses only the reconstruction filter for close particles (magnification) and only the low-pass filter for far particles (minification), resorting to full EWA only in the transition zone.

### [EWA Approximation with Tangent Vector Adjustment](2143-ewa-approximation-with-tangent-vector-adjustment.md)
A high-quality filtering technique for point-based rendering that approximates the EWA resampling filter by dynamically adjusting the tangent vectors of isotropic splats during setup to prevent aliasing during minification, without requiring expensive per-fragment convolution. It sets itself apart from the original EWA framework by using projective mapping and tangent adjustment rather than affine mapping and Gaussians for both reconstruction and low-pass filters, and from Botsch et al. [BHZK05] by avoiding per-fragment filter evaluation, thus eliminating the fragment shader bottleneck.

### [EWA Splatting Renderer (Mesh-Free)](4665-ewa-splatting-renderer-mesh-free.md)
A mesh-free rendering pipeline that projects raw point clouds directly to 2D camera views using EWA projection and Z-buffer occlusion, producing RGB images, label maps, and 2D-to-3D index maps without mesh reconstruction. It differs from its parent [EWA Splatting](1069-ewa-splatting.md) by using simplified screen-aligned spherical impostors with isotropic linear falloff, trading anisotropic, correctly band-limited footprints for a formulation that requires no per-point normals or radii.

### [Surface Splatting and Lighting](9275-surface-splatting-and-lighting.md)
Surface Splatting and Lighting is a family of rendering techniques that represent 3D geometry as unstructured point clouds (surfels), where each point carries position, normal, and color attributes [G]. It solves the problem of rendering continuous, shaded surfaces from sparse or irregular samples without requiring explicit mesh connectivity or topological reconstruction [G]. Unlike standard point rendering which produces aliased dots, surface splatting projects each point as a spatially extended kernel (splat) that covers the surface area, enabling per-pixel shading and antialiasing [G]. It sets itself apart from volume splatting by operating on surface-attached kernels rather than volumetric density fields, and from mesh rendering by avoiding the overhead of mesh generation and maintenance [G].

### [Gathering](9569-gathering.md)
Gathering is a rendering technique where, for each output pixel, contributions are gathered from neighboring pixels to compute the new value. It fits GPUs better than splatting because it writes to a single pixel per iteration, allowing parallel execution.

### [Soft Point Splatting](18505-soft-point-splatting.md)
Soft point splatting is a point cloud rendering technique that reconstructs a continuous signal from irregularly distributed discrete samples using local reconstruction kernels, then resamples the reconstructed signal in image space to produce a 2D feature map. It differs from conventional point renderers (e.g., OpenGL/DirectX) by providing gradients with respect to point positions via the reconstruction kernel, whereas conventional methods project points to single pixels and do not provide such gradients.

### EWA-based Attribute Interpolation
An interpolation method for smooth attribute interpolation of normals and other attributes, based on Elliptical Weighted-Average (EWA) splatting [S23]. It is implemented as a post-rasterisation pass to smoothly interpolate normals and other attributes using EWA splatting, because the CGC data structure does not allow random access to neighboring grid cells [S23]. The method renders cells as round splats with a weighted footprint and accumulates attributes (normals) to the G-buffer [S23]. It provides smooth attribute interpolation compared to standard point-based methods, improving visual quality [S23]. Unlike Laine et al. [12] who use post-processing Poisson disk averaging (expensive, up to 96 samples, fails on specular surfaces), this method interpolates before shading and provides smoother normals without needing TAA or excessive samples [S23]. Unlike Jablonski et al. [10] who use a 3x3 Gaussian filter, this method uses EWA splatting which provides smoother normals [S23]. Unlike storing additional corner values (e.g., 32 instead of 8) which increases memory significantly, this method uses interpolation [S23].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot A)$, where $N$ is the number of particles and $A$ is the average number of pixels covered by a footprint. The computation of the Jacobian and variance transformation is $O(1)$ per particle, but the rasterization of the elliptical footprint is more expensive than isotropic splatting due to the need to evaluate the 2D Gaussian over an elliptical region.
*   **Memory Complexity:** $O(N)$ to store particle data and footprints. The image buffer is $O(W \cdot H)$.
*   **Measured Performance:** On an SGI Indigo with 200 MHz, rendering the MRbrain dataset (2602 viewport) took 30 seconds [S1, unofficial]. On a system with an 866 MHz Pentium-III, the Skull dataset took 11 seconds [S1, unofficial]. Adaptive EWA splatting reduces computational cost by simplifying the filter evaluation [S6, unofficial].
*   **Scaling:** Scales well with parallelization as each particle is processed independently. GPU acceleration can achieve real-time frame rates by leveraging hardware rasterization for the elliptical footprints [S12, unofficial].
*   **Strengths:** Highest visual quality among splatting methods; aliasing-free; handles arbitrary elliptical kernels and perspective projection; watertight rendering.
*   **Limitations:** Computationally expensive due to Jacobian and variance matrix calculations; requires sorting particles back-to-front for correct compositing; complex implementation compared to basic splatting.
*   **When to use:** High-quality offline or interactive volume rendering where aliasing artifacts are unacceptable and hardware support for complex fragment shaders or custom rasterization is available.
*   **When not to use:** Real-time applications with strict performance constraints where simpler isotropic splatting or ray marching is preferred, or when the volume data is sparse and simple splatting suffices.

## Background
EWA Splatting was introduced by Matthias Zwicker, Hanspeter Pfister, Jeroen van Baar, and Markus Gross in 2001 [S9, unofficial][S2]. It is named after Heckbert's Elliptical Weighted Average (EWA) filter for texture mapping [S10, abstract only, unofficial][S2]. The method was developed to address the aliasing artifacts and visual holes in basic splatting, which assumed non-overlapping kernels. By adapting the EWA resampling filter to volume rendering, Zwicker et al. provided a universal splat primitive for both surface and volume data [S2][S13, unofficial]. The technique has been extended to GPU acceleration [S12, unofficial], adaptive filtering [S6, unofficial], and surface splatting with lighting [S8].

## Sources
[S1] Interactive volume ray tracing, https://doi.org/10.22028/d291-25931, fetched 2026-10-26 (unofficial)
[S2] EWA splatting, https://doi.org/10.1109/tvcg.2002.1021576, fetched 2026-10-26
[S3] Does 3D Gaussian Splatting Need Accurate Volumetric Rendering?, https://doi.org/10.1111/cgf.70032, fetched 2026-10-26
[S4] Hardware Accelerated Point Rendering of Isosurfaces, http://wscg.zcu.cz/wscg2003/Papers_2003/J61.pdf, fetched 2026-10-26 (unofficial)
[S5] Real-Time Mono- and Multi-Volume Rendering of Large Medical Datasets on Standard PC Hardware, https://doi.org/10.2312/diss.20058170, fetched 2026-10-26 (unofficial)
[S6] Hardwareaccelerated adaptive ewa volume splatting, https://core.ac.uk/works/16783031, fetched 2026-10-28 (unofficial)
[S7] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S8] A hardware architecture for surface splatting, https://doi.org/10.1145/1275808.1276490, fetched 2026-10-28
[S9] PDF EWA Volume Splatting, https://www.cs.umd.edu/~zwicker/publications/EWAVolumeSplatting-VIS01.pdf, fetched 2026-10-27 (unofficial)
[S10] EWA Volume Splatting - ETH Z, https://cgl.ethz.ch/research/past_projects/surfels/ewavolumesplatting/index.html, fetched 2026-10-27 (abstract only, unofficial)
[S11] EWA Volume Splatting, https://vcg.seas.harvard.edu/publications/20011001-ewa-volume-splatting/paper, fetched 2026-10-27 (unofficial)
[S12] Hardware-Accelerated Volume Rendering, https://vcg.seas.harvard.edu/publications/20040101-hardware-accelerated-volume-rendering/paper, fetched 2026-10-27 (unofficial)
[S13] PDF EWA Splatting: A Novel Framework for Volume Rendering, https://visgraf.github.io/3D-vision/papers/slides/ewa-slides.pdf, fetched 2026-10-27 (unofficial)
[S14] Hardware-Accelerated Adaptive EWA Volume Splatting, https://publications.ri.cmu.edu/storage/publications/pub_files/pub4/chen_wei_2004_1/chen_wei_2004_1.pdf, fetched 2026-10-27
[S15] sebastianlipponer/surface_splatting, https://github.com/sebastianlipponer/surface_splatting, fetched 2026-10-28 (unofficial)
[S16] arminkz/PointCloudRendering, https://github.com/arminkz/PointCloudRendering, fetched 2026-10-28 (unofficial)
[S17] EWA Splatting The Harvard community has made this article openly available. Please share how this access benefits you. Your s..., https://vcg.seas.harvard.edu/publications/20020101-ewa-splatting/paper, fetched 2026-10-28 (unofficial)
[S18] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S19] Volumetric Points - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/teaching/cse616/volPts.pdf, fetched 2026-10-29 (unofficial)
[S20] PDF Review of - EWA Splatting: A Novel Framework for Volume Rendering Based ..., https://visgraf.github.io/3D-vision/papers/reports/IMPA_EWA.pdf, fetched 2026-10-29 (unofficial)
[S21] EWA Splatting - Computer Graphics Laboratory, https://cgl.ethz.ch/Downloads/Publications/Papers/2002/p_Zwi02b.pdf, fetched 2026-10-29 (unofficial)
[S22] Ewa splatting, https://dash.harvard.edu/entities/publication/73120378-88f6-6bd4-e053-0100007fdf3b, fetched 2026-11-01 (unofficial)
[S23] Clustered Grid Cell Data Structure for Isosurface Rendering, https://doi.org/10.24132/jwscg.2020.28.2, fetched 2026-10-26
