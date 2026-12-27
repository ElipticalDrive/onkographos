# DIB-R

Also called: Chen et al. method, DIB-R Gradient Propagation, Differentiable Interpolation-based Rasterization gradients, Differentiable Interpolation-based Renderer, Hybrid Differentiable Renderer

## Overview
DIB-R is a differentiable rendering framework that computes analytical gradients for all pixels in an image by treating foreground rasterization as weighted interpolation of local vertex attributes and background rasterization as distance-based aggregation of global geometry [S2, unofficial][S4]. It solves the problem of non-differentiable standard rasterization by dividing pixels into foreground (covered by faces) and background (uncovered) regions, avoiding the blurriness of soft rasterizers and the vanishing gradients of hard rasterizers [S1, unofficial][S4]. Unlike [Neural 3D Mesh Renderer (NMR)](7042-neural-3d-mesh-renderer-nmr.md) which influences all pixels by all faces causing blurriness, DIB-R assigns each foreground pixel to the single closest face, matching the OpenGL pipeline while enabling gradient flow to occluded faces via the background channel [S2, unofficial].

## How it works
**Inputs:** A 3D mesh $M$ defined by vertices $V$ and faces $F$, camera parameters (model, view, projection matrices), lighting parameters $\gamma$, and material parameters $\theta$ [S2, S3, unofficial].
**Outputs:** An RGB image $I$ and an alpha channel $A$ [S2, S3, unofficial].

**Data Structures:**
*   **Mesh $M$:** Set of vertices $\tilde{v}_k \in \mathbb{R}^2$ (projected 2D positions) and attributes $u_k$ (e.g., color, normal, texture coordinates) [S2, unofficial].
*   **G-buffers:** Intermediate buffers storing surface intersection point $x_p$, surface normal $n_p$, material parameters $\theta_p$, and visibility mask $v_p \in \{0, 1\}$ [S3, unofficial].
*   **Pixel Classification:** Pixels are split into foreground set $I_f$ (covered by at least one face) and background set $I_b$ (uncovered) [S1, S3, unofficial].

**Steps:**

1.  **Vertex Shader (Projection):**
    Project each 3D vertex onto the 2D image plane by multiplying with model, view, and projection matrices. This operation is directly differentiable [S2, unofficial].

2.  **Foreground Rasterization (Interpolation):**
    For every foreground pixel $p_i$:
    *   Perform a z-buffering test to assign the pixel to the closest covering face $f_j$ with vertices $\tilde{v}_0, \tilde{v}_1, \tilde{v}_2$ [S2, unofficial].
    *   Compute barycentric interpolation weights $w_k$ using differentiable functions $\Omega_k$:
        $$ w_k = \Omega_k(\tilde{v}_0, \tilde{v}_1, \tilde{v}_2, \tilde{p}_i), \quad k=0,1,2 $$
        where $\tilde{p}_i$ is the pixel position [S2, unofficial].
    *   Compute pixel value $I_i$ via barycentric interpolation of vertex attributes $u_k$:
        $$ I_i = w_0 u_0 + w_1 u_1 + w_2 u_2 $$
    *   Set alpha value $A_i = 1$ for foreground pixels [S2, unofficial].

3.  **Background Rasterization (Distance-based Aggregation):**
    For every background pixel $p_{i'}$ (not covered by any face):
    *   Compute the 2D projected distance $d(p_{i'}, f_j)$ from the pixel to each face $f_j$ [S2, unofficial].
    *   Compute soft assignment probability $A_{ji'}$ for each face $j$:
        $$ A_{ji'} = \exp\left(-\frac{d(p_{i'}, f_j)}{\delta}\right) $$
        where $\delta$ is a hyper-parameter controlling smoothness [S2, unofficial].
    *   Combine influences from all $n$ faces to compute the alpha channel prediction $A_{i'}$:
        $$ A_{i'} = 1 - \prod_{j=1}^{n} (1 - A_{ji'}) $$
    *   The alpha channel serves as the primary mechanism for background gradient flow, softly back-propagating gradients to all faces with influence proportional to the distance in the alpha channel [S2, unofficial].

4.  **Shading Pass:**
    Approximate outgoing radiance $L_o(x_p, \omega_o)$ using a shading model $S$:
    $$ S(x_p, n_p, \omega_o; \theta_p, \gamma) \approx L_o(x_p, \omega_o) $$
    The shading model takes G-buffer properties ($x_p, n_p, \theta_p$) and lighting parameters $\gamma$ as input [S3, unofficial]. The underlying rendering equation being approximated is:
    $$ L_o(x, \omega_o) = \int_{H_2} f_r(x, \omega_i, \omega_o) L_i(x, \omega_i) |n \cdot \omega_i| d\omega_i $$
    where $H_2$ is the unit hemisphere, $f_r$ is the SV-BRDF, and $L_i$ is incident radiance [S3, unofficial]. Common implementations use a simplified isotropic Disney BRDF for diffuse/specular effects and distant environment maps for lighting [S3, unofficial].

5.  **Gradient Computation:**
    *   **Foreground:** Back-propagate gradients through interpolation to the single closest face. The gradient of pixel value $I_i$ w.r.t vertex attribute $u_k$ is:
        $$ \frac{\partial I_i}{\partial u_k} = \sum_{m=0}^{2} \frac{\partial I_i}{\partial w_m} \frac{\partial w_m}{\partial \tilde{v}_k} $$
        Total gradient w.r.t $u_k$ for a face covering $N$ pixels:
        $$ \frac{\partial L}{\partial u_k} = \sum_{i=1}^{N} \frac{\partial L}{\partial I_i} \frac{\partial I_i}{\partial u_k} $$
        [S2, unofficial]
    *   **Background:** Softly back-propagate gradients to all faces with influence proportional to the distance in the alpha channel [S2, unofficial].
    *   **Material/Lighting:** Compute $\partial I / \partial \{\theta, \gamma\}$ using the chain rule on the differentiable shading model $S$ [S3, unofficial].

**Parameters:**
*   $\delta$: Hyper-parameter controlling the smoothness of the background probability distribution. Value details provided in Appendix of [S2, unofficial].

**Pitfalls:**
*   The alpha channel is available only when a reference alpha mask exists in some implementations/evaluations, and the method may fail to handle complex visibility gradients or render with environment lighting without extensions like DIB-R++ [S4].
*   Standard rasterization is non-differentiable; DIB-R solves this but requires careful handling of the $\delta$ parameter to balance gradient strength and smoothness [S2, unofficial][S4].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Shading complexity depends on the model (e.g., Monte Carlo sampling increases cost) [S3, unofficial].
*   **Memory Complexity:** Not given in the sources. DIB-R++ reduces memory costs compared to path-tracing by assuming direct illumination only [S3, unofficial].
*   **Strengths:** Fully differentiable pipeline; supports optimization for all vertex attributes (positions, colors, normals, texture coordinates); avoids blurriness of soft rasterizers by isolating foreground pixels to single faces; enables inverse graphics without ground-truth 3D supervision [S2, S3, unofficial].
*   **Limitations:** Background gradients depend on the $\delta$ parameter; standard DIB-R assumes direct illumination and ignores self-occlusion in the base formulation [S3, unofficial]. DIB-R++ extends this with a compact shading model for high performance and easy integration with learning frameworks [S3, unofficial].
*   **When to use:** Single-image 3D object prediction, 3D textured object generation, and inverse graphics tasks requiring joint optimization of geometry, material, and lighting [S2, S3, unofficial].
*   **When not to use:** Scenes requiring complex global illumination without ray-tracing extensions, or when reference alpha masks are unavailable for background gradient supervision [S4].

## Background
DIB-R was proposed by Liu et al. [S2, unofficial][S4] as a differentiable rendering framework to enable gradient-based machine learning techniques on 3D geometry. It addresses the non-differentiability of standard rasterization by combining barycentric interpolation for foreground pixels and distance-based aggregation for background pixels [S1, S2, unofficial]. It builds on [Analytical Derivative of Rendering (Mesh)](6761-analytical-derivative-of-rendering-mesh.md) by providing a specific implementation for meshes that handles both covered and uncovered pixels analytically [S2, unofficial]. DIB-R++ was later introduced to support photorealistic effects like non-Lambertian specular reflections and environmental lighting by combining rasterization and ray-tracing [S3, unofficial].

## Sources
[S1] Differentiable Rendering: A Survey, https://doi.org/10.48550/arxiv.2006.12057, fetched 2026-10-26 (unofficial)
[S2] Learning to Predict 3D Objects with an Interpolation-based Differentiable Renderer, https://doi.org/10.48550/arxiv.1908.01210, fetched 2026-10-26 (unofficial)
[S3] DIB-R++: Learning to Predict Lighting and Material with a Hybrid Differentiable Renderer, https://doi.org/10.48550/arxiv.2111.00140, fetched 2026-10-26 (unofficial)
[S4] Jrender: An efficient differentiable rendering library based on Jittor, https://www.sciencedirect.com/science/article/pii/S1524070323000322?via%3Dihub, fetched 2026-11-01
