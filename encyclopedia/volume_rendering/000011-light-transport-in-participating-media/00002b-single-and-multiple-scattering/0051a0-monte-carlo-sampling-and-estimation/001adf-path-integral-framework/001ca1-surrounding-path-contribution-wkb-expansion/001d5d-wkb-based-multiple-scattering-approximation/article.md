# WKB-based Multiple Scattering Approximation

Also called: WKB expansion, WKB expansion of the path integral, WKB Approximation for Multiple Scattering, WKB Path Integral, MPP method, Multiple Path Point (MPP) method, Most Probable Path Method, Most Probable Path (MPP) Approximation

## Overview
The WKB-based Multiple Scattering Approximation is a deterministic method for computing multiply scattered radiance in participating media by approximating the path integral over all possible photon trajectories with contributions from paths surrounding the Most Probable Path (MPP) [S1][S3, unofficial]. It solves the problem of efficiently simulating multiple scattering in sparse or inhomogeneous media where diffusion approximations fail and Monte Carlo methods are computationally expensive [S1, S2]. Unlike Monte Carlo techniques that sample random paths statistically, this approach finds the most important paths directly, acting as an extreme form of variance reduction [S1]. It sets itself apart from the diffusion approximation by not relying on assumptions about radiance distribution character, remaining valid for sparse and inhomogeneous media provided scattering coefficients vary smoothly and the phase function is strongly forward-peaked [S1, S2].

## How it works
**Inputs:**
*   Volume medium defined by spatially varying absorption coefficient $a(\mathbf{x})$ and scattering coefficient $b(\mathbf{x})$ [S1].
*   Anisotropy factor $g$ (or mean square scattering angle $\langle \theta^2 \rangle$) [S1][S3, unofficial].
*   Initial radiance source $L_0(\mathbf{x}', \vec{\omega}')$ [S3, unofficial].
*   Camera position $\mathbf{x}$ and viewing direction $\vec{\omega}$ [S3, unofficial].
*   Light source position $\mathbf{x}_{light}$ and direction $\vec{\omega}_{light}$ (or volume light attenuation data) [S3, unofficial].

**Outputs:**
*   Radiance $L(\mathbf{x}, \vec{\omega})$ at the camera [S3, unofficial].

**Data Structures:**
*   **Volume Grid:** Stores $a(\mathbf{x})$ and $b(\mathbf{x})$ for spatial queries [S1].
*   **Light Attenuation Volume:** Precomputed scattering number $\ell_2$ from light to each voxel, used to avoid expensive integration during rendering [S3, unofficial].
*   **Path Parameters:** Accumulated spatial variability $\ell_{acc}$, current displacement $\mathbf{d}$, current direction $\vec{\beta}$ [S1].

**Constants:**
*   $\alpha = \frac{1}{4(1-g)} = \frac{1}{2\langle\theta^2\rangle}$ [S1][S3, unofficial].
*   $N$: Precomputed normalization constant for the multiply-scattered phase function $P_{MS}$ [S3, unofficial].

**Step-by-Step Method:**

1.  **Preprocessing (Light Attenuation):**
    For each light source, compute the scattering number $\ell_2(\mathbf{x})$ from the light to every voxel $\mathbf{x}$ in the volume. This is done by integrating the scattering coefficient along the straight line from the light to $\mathbf{x}$:
    $$ \ell_2(\mathbf{x}) = \int_0^{S_{light}} b(\mathbf{x}_{light} + s'\vec{\omega}_{light}) ds' $$
    Store this in a volume texture [S3, unofficial].

2.  **Ray Marching Setup:**
    For each pixel, cast a ray from camera $\mathbf{x}$ in direction $\vec{\omega}$ [S3, unofficial]. Initialize accumulated radiance $L_{total} = 0$ [G]. Initialize accumulated spatial variability $\ell_{acc} = 0$ [S1].

3.  **Marching Loop:**
    While the ray is inside the volume:
    a. **Determine Step Size:** Choose a step size $d\ell$ in spatial variability. A sensible value is estimated from optical properties (e.g., related to $1/b$) [S1].
    b. **Update Accumulated Variability:** $\ell_{acc} \leftarrow \ell_{acc} + d\ell$ [S1].
    c. **Construct MPP Segment:**
       The MPP is parameterized by spatial variability $\ell$ [S1]. To find the point on the MPP corresponding to $\ell_{acc}$, we must reconstruct the path from the start to avoid error accumulation [S1].
       
       i. **Calculate Total Scattering Number:**
          If the path connects camera to light, the total scattering number is $\ell = \ell_{camera} + \ell_{light}$ [S3, unofficial]. In the rendering algorithm, $\ell_{camera}$ is the current $\ell_{acc}$ and $\ell_{light}$ is retrieved from the precomputed volume at the current ray position [S3, unofficial].
       
       ii. **Compute Propagation Direction $\vec{\beta}$:**
           The direction uniformly rotates from initial $\vec{\omega}$ to final $\vec{\omega}'$ (direction to light) with respect to $\ell$ [S1].
           Define the total angle change $\theta$ between $\vec{\omega}$ and $\vec{\omega}'$ [S1].
           In a rotated frame where $\vec{\omega}$ aligns with the z-axis $\vec{z}$, the direction at accumulated variability $\ell_{acc}$ is:
           $$ \theta(\ell_{acc}) = \theta \left( 1 - \frac{\ell_{acc}}{\ell} \right) $$
           $$ \vec{\beta}_{local} = \begin{pmatrix} \sin(\theta(\ell_{acc})) \cos(\phi) \\ \sin(\theta(\ell_{acc})) \sin(\phi) \\ \cos(\theta(\ell_{acc})) \end{pmatrix} $$
           where $\phi$ is the azimuthal angle between the plane defined by $\vec{\omega}$ and $\vec{\omega}'$ and the reference plane [S1].
           Rotate back to the original frame:
           $$ \vec{\beta} = R^{-1} \vec{\beta}_{local} $$
           where $R$ is the rotation matrix that maps $\vec{\omega}$ to $\vec{z}$ [S1].
           
       iii. **Compute Displacement $\mathbf{d}$:**
           The displacement from the start point $\mathbf{x}$ is given by the implicit equation:
           $$ \mathbf{d}(\ell_{acc}) = \int_0^{\ell_{acc}} \frac{1}{b(\mathbf{x} + \mathbf{d}(\ell'))} \vec{\beta}(\ell') d\ell' $$
           Since this is implicit, it is solved incrementally [S1]. However, the source notes that the full path is reconstructed from scratch at each step to ensure accuracy [S1]. In practice, this integral is approximated by summing contributions over small steps $d\ell'$, using the local $b$ and $\vec{\beta}$ at each sub-step [S1][S3, unofficial].
           
           *Note:* The source states that constructing curved MPPs is complicated and the algorithm often approximates the true curved path with two linear segments (camera to point, point to light) [S3, unofficial]. If using the linear approximation, $\vec{\beta}$ is constant between the camera and the current point, and the displacement is simply $\mathbf{d} = \vec{\omega} \cdot \Delta s$, where $\Delta s$ is derived from $\ell$ via $b$. However, the rigorous WKB formulation uses the curved MPP [S1].
           
    d. **Evaluate Contribution:**
       Calculate the radiance contribution at the current point $\mathbf{x}_{curr} = \mathbf{x} + \mathbf{d}(\ell_{acc})$.
       
       i. **Absorption and Curvature Weight:**
          The weight includes the exponential of the negative action. The action $A$ is split into absorption and curvature parts.
          $$ \text{Weight} = \exp\left(-\int_0^{\ell_{acc}} \frac{a}{b} d\ell'\right) \times \exp(-A_c) $$
          The curvature part $A_c$ is approximated as:
          $$ A_c \approx \frac{\alpha (\Delta \theta)^2}{\ell} $$
          where $\Delta \theta$ is the total angle change along the path segment [S3, unofficial].
          
       ii. **Multiply-Scattered Phase Function:**
           $$ P_{MS} = \frac{1}{N} P\left( \frac{\theta}{\sqrt{\ell} / (1 - \exp(-\ell))} \right) $$
           where $P$ is the base phase function and $\theta$ is the scattering angle [S3, unofficial].
           
       iii. **Blurring Width:**
           The contribution is integrated over a plane perpendicular to the MPP with a Gaussian blur of width $w(\ell)$:
           $$ w^2 = \frac{\langle \theta^2 \rangle \ell S^2}{24(1 + \langle \theta^2 \rangle (a/b)\ell^2/12)} $$
           where $S$ is the physical path length corresponding to $\ell$ [S3, unofficial].
           
       iv. **Source Radiance Integration:**
           The term $\int_{plane \perp MPP} gauss(\mathbf{x}', w(\ell)) L_0(\mathbf{x}', \vec{\omega}') d\mathbf{x}'$ is approximated by sampling the light attenuation volume or precomputed light field at the current position [S3, unofficial].
           
       v. **Accumulate:**
           $$ L_{total} \leftarrow L_{total} + \text{Weight} \times P_{MS} \times L_{source\_term} \times d\ell $$

4.  **Edge Cases and Pitfalls:**
    *   **Implicit Displacement:** The displacement equation is implicit. It must be solved incrementally or by reconstruction from scratch [S1].
    *   **Inhomogeneous Media:** The scattering number $\ell$ must be computed via integration $\ell = \int b(\mathbf{x}_{start} + s'\vec{\omega}) ds'$, not simple distance multiplication [S3, unofficial].
    *   **Curved MPPs:** Exact curved MPPs are complex to construct. The method often uses a linear approximation (two segments) for efficiency, which simplifies $A_c$ [S3, unofficial].
    *   **Forward-Peaked Assumption:** The method assumes the phase function is strongly forward-peaked [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_multiple_scattering(volume, light_attenuation_volume, camera_pos, camera_dir, light_dir, g, alpha, N):
    L_total = 0.0
    l_acc = 0.0
    step_dL = estimate_step_size(volume, camera_pos)  # [S1]
    
    while camera_pos is inside volume:
        l_light = light_attenuation_volume.sample(camera_pos)  # [S3, unofficial]
        l_total = l_acc + l_light  # [S3, unofficial]
        
        theta = angle_between(camera_dir, light_dir)  # [S1]
        phi = azimuth_angle(camera_dir, light_dir)  # [S1]
        theta_l = theta * (1.0 - l_acc / l_total)  # [S1]
        beta_local = vector_from_spherical(theta_l, phi)  # [S1]
        R = rotation_matrix(camera_dir, z_axis)  # [S1]
        beta = inverse(R) @ beta_local  # [S1]
        
        # Displacement d is implicit; reconstructed from scratch each step [S1]
        d = compute_displacement(volume, beta, l_acc)  # [S1]
        current_pos = camera_pos + d  # [S1]
        
        a_over_b = volume.absorption(current_pos) / volume.scattering(current_pos)  # [S3, unofficial]
        weight_abs = exp(-a_over_b * l_acc)  # [S3, unofficial]
        
        delta_theta = theta  # total angle change
        A_c = alpha * (delta_theta ** 2) / l_total  # [S3, unofficial]
        weight_curv = exp(-A_c)  # [S3, unofficial]
        
        theta_scatter = angle_between(beta, light_dir)  # [S3, unofficial]
        P_MS = (1.0 / N) * base_phase_function(theta_scatter / sqrt(l_total) / (1.0 - exp(-l_total)))  # [S3, unofficial]
        
        S = physical_length_from_l(l_total, volume)  # [S3, unofficial]
        w_sq = (mean_theta_sq * l_total * S**2) / (24.0 * (1.0 + mean_theta_sq * (a_over_b) * l_total**2 / 12.0))  # [S3, unofficial]
        
        L_source = light_attenuation_volume.sample(current_pos)  # [S3, unofficial]
        
        contribution = weight_abs * weight_curv * P_MS * L_source * step_dL  # [S3, unofficial]
        L_total += contribution
        
        l_acc += step_dL
        camera_pos += beta * step_dL  # approximate march
        step_dL = estimate_step_size(volume, camera_pos)  # [S1]
        
    return L_total
```

## Subtopics

### [Premoze et al. Path Integration](12248-premoze-et-al-path-integration.md)
An approximation that decomposes radiative transfer into smaller problems using Green function propagators, finding the most important paths analytically. It is valid for sparse and inhomogeneous media with smooth scattering coefficients and forward-peaked phase functions, unlike the diffusion approximation.

## Operating characteristics
*   **Time Complexity:** $O(N \cdot M)$ where $N$ is the number of sampling points along the ray and $M$ is the cost of evaluating the MPP and blur width. Preprocessing is $O(V)$ where $V$ is the volume size.
*   **Memory Complexity:** $O(V)$ for storing light attenuation volumes and optical properties.
*   **Performance:** Significantly faster than Monte Carlo for multiple scattering in dense media due to extreme variance reduction [S1]. Performance scales well with resolution as it avoids stochastic noise.
*   **Strengths:** Deterministic, low noise, handles inhomogeneous media, no diffusion approximation limits [S1, S2].
*   **Limitations:** Assumes forward-peaked scattering, complex MPP construction for curved paths, requires precomputed light attenuation volumes for efficiency [S1][S3, unofficial].
*   **When to Use:** Sparse or inhomogeneous media with forward-peaked scattering where Monte Carlo is too slow or noisy.
*   **When Not to Use:** Highly backscattering media, highly discontinuous optical properties, or when exact multiple scattering paths are required without approximation.

## Background
The method originates from the path integral formulation of light transport in participating media, derived by Tessendorf [S1][S3, unofficial]. The WKB (Wentzel-Kramer-Brillouin) expansion was applied to this path integral to approximate the propagator by summing contributions over paths around the Most Probable Path (MPP) [S1][S3, unofficial]. The MPP is the path that minimizes the effective attenuation (action) [S1]. The method was popularized in computer graphics by Premoze et al. [S1][S3, unofficial] for practical rendering of multiple scattering effects. It builds on the theoretical work of Wilson and Wang [S1] and Tessendorf [S1][S3, unofficial].

## Sources
[S1] Path Integration for Light Transport in Volumes, https://doi.org/10.2312/egwr/egwr03/052-063, fetched 2026-10-26
[S2] PDF Practical Rendering of Multiple Scattering Effects in Participating Media, https://cseweb.ucsd.edu/~ravir/HRPIEG.pdf, fetched 2026-10-28
[S3] PDF Practical Rendering of Multiple Scattering Effects in ParticipatingMedia, https://www.cs.cornell.edu/courses/cs667/2005sp/readings/premoze04.pdf, fetched 2026-10-28 (unofficial)
