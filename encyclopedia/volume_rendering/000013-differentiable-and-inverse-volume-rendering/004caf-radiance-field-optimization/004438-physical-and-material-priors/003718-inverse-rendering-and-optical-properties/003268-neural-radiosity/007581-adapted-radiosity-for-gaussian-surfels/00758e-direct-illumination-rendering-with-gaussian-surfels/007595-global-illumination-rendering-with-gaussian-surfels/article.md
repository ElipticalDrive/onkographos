# Global Illumination Rendering with Gaussian Surfels

Also called: Forward Global Illumination with Gaussian Surfels, Differentiable global illumination on Gaussian surfels

## Overview
This method extends the Gaussian surfel framework to model global illumination by deriving a forward rendering equation from the physically-based rendering equation [S1]. It solves for outgoing radiance in scenes with inter-reflections by treating light sources as special Gaussian surfels and assuming non-overlapping kernels to apply a weighted residual form [S1]. Unlike direct illumination methods, it accounts for indirect light transport, enabling accurate geometry reconstruction in scenes with rich inter-reflections [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ Gaussian surfels (kernels), each defined by position, orientation, opacity $\alpha$, and material properties (diffuse albedo, shininess, emission) [S1]. Light sources are represented as specific kernels [S1].
*   **Outputs:** Outgoing radiosity $\mathbf{B}_i^c$ for each kernel $i$, which is then rasterized to produce the final image [S1].

**Data Structures:**
*   **Kernel $i$:** Contains position $\mathbf{p}_i$, normal $\mathbf{n}_i$, opacity $\alpha_i(\mathbf{x})$, material BRDF $\mathbf{f}_i$, and emission $\mathbf{E}_i^c$ [S1].
*   **Visibility Term $V_{ji}$:** A continuous visibility function accounting for semi-opaque primitives and distance attenuation [S1].

**Assumptions:**
1.  Material, emission, and outgoing radiance are constant within each kernel [S1].
2.  There is no overlapping between any two Gaussian surfels [S1].

**Formulas:**
The simplified forward rendering equation for global illumination is [S1]:

$$
\mathbf{B}_i^c = \mathbf{E}_i^c + \sum_{j=1}^N \int_{P_i} \int_{P_j} \mathbf{f}_i(\omega_l) \left( \mathbf{Y}(\omega_l)^T \mathbf{B}_j^c \right) V_{ji} \, d\mathbf{x}' \, d\mathbf{x}
$$

Where:
*   $\mathbf{B}_i^c$: Outgoing radiosity of kernel $i$ [S1].
*   $\mathbf{E}_i^c$: Emission of kernel $i$ [S1].
*   $\mathbf{f}_i(\omega_l)$: Absorbed material BRDF term for kernel $i$ [S1].
*   $\mathbf{Y}(\omega_l)$: Spherical harmonic basis vector for direction $\omega_l$ [S1].
*   $\mathbf{B}_j^c$: Outgoing radiosity of source kernel $j$ [S1].
*   $V_{ji}(\mathbf{x}', \mathbf{x})$: Visibility term from source point $\mathbf{x}'$ in kernel $j$ to target point $\mathbf{x}$ in kernel $i$ [S1].
*   $P_j, P_i$: Support domains of kernels $j$ and $i$ [S1].

The visibility term is defined as [S1]:

$$
V_{ji}(\mathbf{x}', \mathbf{x}) = \frac{|\mathbf{n}_i \cdot \omega_I| |\mathbf{n}_j \cdot \omega_I|}{\|\mathbf{x} - \mathbf{x}'\|_2^2} \kappa_i(\mathbf{x}) \alpha_j(\mathbf{x}') \prod_{k=1}^{j-1} (1 - \alpha_k)
$$

Where:
*   $\omega_I = \frac{\mathbf{x} - \mathbf{x}'}{\|\mathbf{x} - \mathbf{x}'\|_2^2}$: Incoming direction vector [S1].
*   $\mathbf{n}_i, \mathbf{n}_j$: Normals of kernels $i$ and $j$ [S1].
*   $\kappa_i(\mathbf{x})$: Kernel function (e.g., Gaussian) for kernel $i$ at point $\mathbf{x}$ [S1].
*   $\alpha_j(\mathbf{x}')$: Opacity of kernel $j$ at point $\mathbf{x}'$ [S1].
*   $\prod_{k=1}^{j-1} (1 - \alpha_k)$: Visibility accumulation from previous kernels, implying a fixed kernel ordering [S1].

**Special Cases for Light Sources:**
When kernel $j$ represents a light source, the integration over $P_j$ is skipped [S1]:
1.  Directly sample the central point of kernel $j$ as $\mathbf{x}'$ [S1].
2.  Disable the dot product between the normal and incoming direction for kernel $j$ in $V_{ji}$ (i.e., remove $|\mathbf{n}_j \cdot \omega_I|$) [S1].
3.  If the light is directional, further disable the inverse square falloff in $V_{ji}$ (i.e., remove $\frac{1}{\|\mathbf{x} - \mathbf{x}'\|_2^2}$) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def solve_global_illumination(kernels, num_iterations):
    # Initialize outgoing radiosity B^c for all kernels [S1]
    B = [kernel.emission for kernel in kernels]
    
    for step in range(num_iterations):
        B_next = [None] * len(kernels)
        for i, kernel_i in enumerate(kernels):
            emission = kernel_i.emission
            indirect_radiance = 0.0
            
            for j, kernel_j in enumerate(kernels):
                # Handle light sources: skip integration over P_j, sample center as x' [S1]
                if kernel_j.is_light_source:
                    x_prime = kernel_j.center
                    # Disable normal dot product for light source in V_ji [S1]
                    V_ji = compute_visibility(kernel_i, kernel_j, x_prime, disable_light_normal=True)
                    # For directional lights, disable inverse square falloff in V_ji [S1]
                else:
                    # Integrate over supports P_i and P_j [S1]
                    # Note: Exact quadrature/sampling method not specified in sources [Comment]
                    x_prime = sample_point(kernel_j.support)
                    x = sample_point(kernel_i.support)
                    V_ji = compute_visibility(kernel_i, kernel_j, x_prime, x)
                
                # Compute integrand: f_i(omega_I) * (Y(omega_I)^T * B_j^c) * V_ji [S1]
                omega_I = (x - x_prime) / norm(x - x_prime)**2  # [S1]
                contribution = kernel_i.brdf(omega_I) * (spherical_harmonics_basis(omega_I).dot(B[j])) * V_ji
                indirect_radiance += contribution
                
            B_next[i] = emission + indirect_radiance
        B = B_next
        
    return B

def compute_visibility(kernel_i, kernel_j, x_prime, x=None, disable_light_normal=False):
    # Implements V_ji formula [S1]
    if disable_light_normal:
        # Remove |n_j . omega_I| term for light sources [S1]
        term_normals = abs(dot(kernel_i.normal, omega_I))
    else:
        term_normals = abs(dot(kernel_i.normal, omega_I)) * abs(dot(kernel_j.normal, omega_I))
    
    dist_sq = norm(x - x_prime)**2
    attenuation = term_normals / dist_sq
    kernel_weight = kernel_i.kernel_func(x)
    opacity = kernel_j.opacity_at(x_prime)
    occlusion = product(1 - kernel_k.opacity for k in range(j))
    return attenuation * kernel_weight * opacity * occlusion
```

**Pitfalls:**
*   The equation is recursive, requiring an iterative solver [S1].
*   Under sparse view settings, the optimized Gaussian surfel layout may not capture fine details, resulting in jaggy shadows [S1].
*   Scene-level extensions introduce efficiency challenges and variance issues due to complicated occlusion and increased indirect illumination effects [S1].
*   Highly shiny objects exhibit obvious artifacts due to the finite spherical harmonics basis limitation [S1].

## Subtopics

### Scene Component Decomposition
Separates a fully rendered scene into distinct material properties (diffuse albedo, shininess) and illumination components (direct illumination, indirect illumination) [S1]. To extract direct illumination, run the progressive refinement solver for exactly one step [S1]. To extract indirect illumination, compute the difference between the full rendering result and the direct illumination result [S1]. This method is demonstrated on the "CupPlane" scene and a synthetic enclosed box with 7 objects [S1]. Optimization using only direct illumination fails in scenes with rich inter-reflections, requiring global illumination for reasonable geometry reconstruction [S1].

## Operating characteristics
*   **Time Complexity:** The time cost roughly increases linearly as the number of primitives increases, but also depends on the specific distribution of primitives [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Supports both near-field and far-field light sources; derives from physically-based rendering for correctness; enables view-independent rendering with diffuse and specular effects; allows for scene decomposition and relighting [S1].
*   **Limitations:** Requires solving a recursive system; assumes non-overlapping kernels; optimization with direct illumination only fails in complex inter-reflection scenes [S1].
*   **When to use:** When global illumination effects (inter-reflections) are significant, or when scene decomposition (material/illumination separation) is required [S1].
*   **When not to use:** When direct illumination is sufficient, or when the non-overlapping kernel assumption is violated [S1].

## Background
This method builds on classic radiosity theory but derives its forward rendering equation directly from the physically-based rendering equation [Kajiya 1986] [S1]. It is the first work to derive differentiable global illumination on Gaussian surfels, enabling applications such as sparse-view relighting, material editing, and accurate geometry reconstruction [S1]. The approach was presented in "Differentiable Light Transport with Gaussian Surfels via Adapted Radiosity for Efficient Relighting and Geometry Reconstruction" [S1].

## Sources
[S1] Differentiable Light Transport with Gaussian Surfels via Adapted Radiosity for Efficient Relighting and Geometry Reconstruction, https://doi.org/10.1145/3763305, fetched 2026-10-27
