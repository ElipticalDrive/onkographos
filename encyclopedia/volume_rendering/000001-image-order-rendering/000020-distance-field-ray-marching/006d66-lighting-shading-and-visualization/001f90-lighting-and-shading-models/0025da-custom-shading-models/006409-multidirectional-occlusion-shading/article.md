# Multidirectional Occlusion Shading

Also called: ISMOS (Image Space Multidirectional Occlusion Shading Model), Image Space Multidirectional Occlusion Shading Model, M-DOS, MOS, Multidirectional OS, Multidirectional Occlusion Model

## Overview
Multidirectional Occlusion Shading (MOS) is a shading model for direct volume rendering that simulates directional light scattering to provide realistic soft shadows and depth cues [S4]. It extends the original Directional Occlusion Shading (DOS) model by allowing arbitrary light source positioning within the hemisphere defined by the view vector, rather than constraining the light to the viewing direction [S1][S4]. Unlike gradient-based shading models, MOS is gradient-free, making it suitable for noisy modalities like ultrasound where gradient estimation performs poorly [S4]. It achieves this by using elliptical convolution kernels derived from a tilted cone-shaped phase function, decoupling the light direction from the view direction without requiring precomputation [S4].

## How it works
MOS operates in two primary variants: a slice-based volume rendering approach (the original MOS method) and an image-space approach (ISMOS) [S2, S4]. The slice-based method is the foundational algorithm described in the primary source [S4], while ISMOS provides an image-space approximation [S2].

### Inputs and Outputs
**Inputs:**
- Volume dataset (opacity $\alpha$ and color $c$ per voxel/slice) [S4].
- View direction $\mathbf{v}$ (typically $(0,0,1)$ in view space) [G].
- Light direction $\mathbf{l}$ (arbitrary vector within the view hemisphere) [S4].
- Aperture angle $\theta$ (controls scattering extent) [S4].
- Tilt angle $\alpha$ (controls light direction relative to view) [S4].
- Kernel texture size (typically $128 \times 128$) [S4].

**Outputs:**
- Final rendered image with soft shadows and directional shading [S4].
- Occlusion buffer (opacity buffer) used for iterative convolution [S4].

### Data Structures
1.  **Opacity Buffer ($O$):** A 2D texture storing accumulated opacity. Initialized to zero [S4].
2.  **Color Buffer ($C$):** A 2D texture storing the accumulated color contribution [S4].
3.  **Elliptical Kernel Texture ($G_\epsilon$):** A 2D texture storing the weighting function of the elliptical footprint. Size $128 \times 128$ [S4].
4.  **Light Source Parameters:** $\theta, \alpha$, and rotation angles defining the light position [S4].

### Geometric Model and Kernel Derivation
The core of MOS is the approximation of light transport using a tilted cone-shaped phase function $\Phi_{\theta,\alpha}$ [S4].
-   $\theta$: Aperture angle of the cone.
-   $\alpha$: Tilt angle of the cone axis relative to the view direction.
-   Constraint: $\alpha \in [0, \frac{\pi}{2} - \theta)$ to prevent the cone-section from degenerating into hyperbolas or parabolas [S1][S4].

The intersection of this tilted cone with the slice plane forms an ellipse $\epsilon$ [S4]. The kernel $G_\epsilon$ is defined by the geometry of this ellipse [S4]. The weight-distribution in $G_\epsilon$ depends only on the tilt, aperture, light direction, and slice distance [S4].

**Step 1: Calculate Ellipse Axes**
Given a reference radius $R$ and distance $d$ (derived from light source geometry):
1.  Calculate $a_1$ and $a_2$, the distances from the center $O$ to the edges of the ellipse along the major axis:
    $$ a_1 = R \cdot \frac{\sin(\frac{\pi}{2} - \theta)}{\sin(\frac{\pi}{2} + \theta - \alpha)} $$
    $$ a_2 = R \cdot \frac{\sin(\frac{\pi}{2} + \theta)}{\sin(\frac{\pi}{2} - \theta - \alpha)} $$
2.  Calculate the major axis $A$ and the center offset $k_{OC}$:
    $$ A = \frac{a_1 + a_2}{2} $$
    $$ k_{OC} = \frac{|a_2 - a_1|}{2} $$
    Here, $C$ is the center of the ellipse and $O$ is the point of highest incident energy (projection of the light vector) [S4].
3.  Calculate the minor axis $B$. Let $R'$ be a modified radius and $d'$ be a modified distance (details of $R', d'$ depend on specific geometric setup involving circle $\kappa$ intersecting the ellipse):
    $$ B = \sqrt{R'^2 - k_{OC}^2 + d'^2} $$
    [S4]

**Step 2: Define Weighting Function**
The kernel weight $W_L(x,y)$ at position $(x,y)$ relative to the ellipse center is defined implicitly:
$$ W_L(x,y) = 1 - k $$
where $k$ is the solution to the quadratic equation:
$$ \frac{(x - (1-k)k_{OC})^2}{A^2} + \frac{y^2}{B^2} = k^2 $$
The kernel is aligned with the light direction by rotating it so its major axis aligns with the 2D projection of the light vector $\mathbf{L}'$ on the viewing plane [S4].

### Algorithm: Slice-Based MOS
This method performs front-to-back volume rendering with incremental blurring of the opacity buffer [S4].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Initialization
O_prev = [0.0] * (width * height)  # Previous slice's opacity buffer
C_final = [0.0] * (width * height)  # Final accumulated color

# Precompute Kernel
# Calculate A, B, k_OC based on theta, alpha, R, d
# Generate G_epsilon texture of size 128x128
# Rotate G_epsilon so major axis aligns with projection of light vector L'
# Scale G_epsilon to fit texture bounding box (inverse scaling applied during access)

for i in range(num_slices):
    # 1. Calculate Modulation Factor
    O_blurred = Convolve(O_prev, G_epsilon)  # 2D convolution of previous opacity buffer with elliptical kernel
    
    # Calculate visibility/modulation factor lambda_i
    lambda_i = 1.0 / (1.0 + O_blurred)
    
    # 2. Render Current Slice
    c_i, alpha_i = SampleVolumeSlice(i)  # Sample volume data for slice i
    
    # 3. Apply Occlusion Shading
    c_shaded = c_i * lambda_i
    
    # 4. Update Opacity Buffer
    O_curr = O_blurred + alpha_i
    
    # 5. Composite
    C_final = c_shaded * alpha_i + C_final * (1.0 - alpha_i)
    
    # Update for next iteration
    O_prev = O_curr

return C_final
```

### Algorithm: ISMOS (Image-Space Approximation)
ISMOS computes occlusion in image space using color and depth buffers, decoupled from the rendering pipeline [S2].

**Inputs:**
- Color buffer $C_p$.
- Depth buffer $D$ (inverted: $1.0 - z$) [S2].
- Light source hemisphere centered at $(0.5, 0.5, 0.0)$ with radius $R$ [S2].
- $N$ light sample points $L_{sp}$ on a disk of radius $d$ [S2].
- Multiple depth layers (e.g., four front-most layers) to handle transparent objects [S2].

**Steps:**
1.  **Light Sample Generation:**
    Generate $N$ uniform sample points on a disk [S2]. Rotate them to place on the hemisphere using rotation matrices $R_z(\theta) R_y(\phi)$ [S2].
    $$ R_z(\theta) R_y(\phi) = \begin{pmatrix} \cos(\theta)\cos(\phi) & -\sin(\theta) & \cos(\theta)\sin(\phi) \\ \sin(\theta)\cos(\phi) & \cos(\theta) & \sin(\theta)\sin(\phi) \\ \sin(\phi) & 0 & \cos(\phi) \end{pmatrix} $$
    where $0 \le \theta \le 2\pi$ and $0 \le \phi \le \pi$ [S2].

2.  **Full Occlusion Test:**
    For each pixel $P$ and light sample $L_{sp}$:
    - Define path $r(t) = P(1-t) + L_{sp}t$ for $t \in [0, 1]$ [S2].
    - Sample $N_R$ test points along the path with increment $\Delta t = t_b / N_R$, where $t_b < 1.0$ is the boundary [S2].
    - Compare $z$-value of $r(t)$ with depth buffer [S2]. If depth buffer $z > r(t)_z$, the path is occluded [S2].
    - Count occluded samples $N_o$.
    - Full Occlusion Factor: $Occ = \frac{N_o}{N}$ [S2].

3.  **Partial Occlusion (Optional):**
    - Initialize $Occ_i = 0$ for each light sample [S2].
    - Ray march from $P$. If path hits transparent medium with opacity $\alpha_t$ at $r(t)$:
      $$ Occ_i = (1 - Occ_i) \cdot \alpha_t + Occ_i $$
    - Terminate if $r(t)$ is outside bounds, $Occ_i = 1$, or $t=1$ [S2].
    - Total Occlusion: $Occ = \frac{\sum_i Occ_i}{N}$ [S2].

4.  **Final Color:**
    $$ C_{final} = C_p \cdot I_L \cdot \max((1.0 - Occ), I_{amb}) $$
    where $I_L \propto \|L_c - P\|^{-2}$ is light intensity attenuation, and $I_{amb}$ is an ambient term to prevent black pixels [S2].

### Parameters
-   **Aperture $\theta$:** Controls the extent of the scattering lobe [S4].
-   **Tilt $\alpha$:** Controls the direction of the light source relative to the view [S4].
-   **Kernel Size:** $128 \times 128$ texture [S4].
-   **Light Samples $N$:** Number of discrete light points for ISMOS [S2].

### Edge Cases and Pitfalls
-   **Degenerate Geometry:** If $\alpha \ge \frac{\pi}{2} - \theta$, the cone-section degenerates into hyperbolas or parabolas, breaking the elliptical kernel assumption [S1][S4].
-   **Precision Loss:** Massive downscaling of the coordinate system to fit the kernel into the texture bounding box may lead to a loss of precision [S4].
-   **Light Position:** Light sources must be positioned in the viewer’s hemisphere for the slice-based method [S1].
-   **Noisy Data:** While MOS is gradient-free, extremely noisy data may still require careful tuning of $\theta$ to avoid visual artifacts [S4].

## Operating characteristics
-   **Time Complexity:** Exact time complexity is not given in the sources. The method requires no pre-computation and allows interactive frame rates [S4]. ISMOS computes occlusion per pixel per light sample [S2].
-   **Memory Complexity:** Requires storage for the opacity buffer, color buffer, and kernel texture [S4]. ISMOS requires additional depth layers (e.g., 4) for transparent objects [S2].
-   **Performance:** The method requires no pre-computation and allows interactive frame rates with negligible performance penalty compared to state-of-the-art models [S4]. ISMOS is decoupled from the rendering pipeline, allowing low memory overhead [S2].
-   **Strengths:** Supports arbitrary light positioning, soft shadows, first-order scattering, and is gradient-free (suitable for ultrasound) [S1, S4]. No precomputation or additional data storage compared to shadow maps or light volumes [S4].
-   **Limitations:** Light sources are constrained to the view hemisphere in the slice-based method [S1]. Slightly higher rendering time than symmetric DOS due to complex elliptical kernels [S1].

## Background
Multidirectional Occlusion Shading was introduced by Veronika Šoltészová, Daniel Patel, Stefan Bruckner, and Ivan Viola in 2010 [S4]. It extends the Directional Occlusion Shading (DOS) model by Mathias Schott et al. (MS-DOS) [SPH*09], which constrained light to the viewing direction [S4]. The method was implemented as a plugin to VolumeShop using C++ and OpenGL/GLSL [S4]. It has been used to visualize CT datasets (gecko, carp, human foot, hand, thorax) and 3D cardiac ultrasound [S4]. A user study with 42 participants showed that 92.86% favored the top-left illumination in hand visualizations and 97.62% in thorax visualizations, indicating strong depth cues [S4].

## Sources
[S1] Interactive Volume Rendering with Volumetric Illumination, https://doi.org/10.2312/conf/eg2012/stars/053-074, fetched 2026-10-26
[S2] Approximate Image-Space Multidirectional Occlusion Shading Model for Direct Volume Rendering, https://doi.org/10.3390/app11125717, fetched 2026-10-26
[S3] A Comparison of Volumetric Illumination Methods by Considering their Underlying Mathematical Models, https://ep.liu.se/ecp/094/005/ecp13094005.pdf, fetched 2026-10-28 (unofficial)
[S4] A Multidirectional Occlusion Shading Model for Direct Volume Rendering, https://vis.uib.no/wp-content/papercite-data/pdfs/Solteszova-2010-MOS.pdf, fetched 2026-10-29
