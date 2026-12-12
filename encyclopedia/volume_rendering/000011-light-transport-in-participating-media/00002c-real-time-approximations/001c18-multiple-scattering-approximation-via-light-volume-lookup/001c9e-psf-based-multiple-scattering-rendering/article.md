# PSF-based Multiple Scattering Rendering

Also called: Elek et al. (2013) Screen-Space Multiple Scattering, Elek et al. method, PSF convolution method, Point Spread Function method, Screen-Space Multiple Scattering

## Overview
PSF-based Multiple Scattering Rendering approximates light transport in participating media by modeling multiple scattering as a spatial convolution of incident illumination with a Point Spread Function (PSF) [S2][S3, unofficial]. It solves the problem of expensive direct simulation of multiple scattering by exploiting the qualitative observation that multiple scattering causes blurring and attenuation of the incident radiance distribution [S1][S2]. Unlike diffusion approximations which are limited to optically dense, homogeneous media with uniform angular distribution, this method handles spatially varying general materials and highly directional effects [S2][S3, unofficial]. It differs from its sibling [Beam Spreading Width Model](1193-beam-spreading-width-model.md) by explicitly deriving the PSF from path integration analysis to filter screen-space images, and from [In-Scattering Approximation](2215-in-scattering-approximation.md) by treating the entire light transport as a preprocessed convolution operation [S4, unofficial].

## How it works
The method operates in two phases: preprocessing (offline or per-light) and rendering (screen-space filtering) [S2][S4, unofficial]. It assumes homogeneous media [S4, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   $L$: Input image (radiance) rendered in a vacuum [S4, unofficial].
    *   $D$: Depth buffer (distance from camera to surface for each pixel) [S4, unofficial].
    *   Medium optical properties: absorption coefficient $\sigma_a$, scattering coefficient $\sigma_s$, anisotropy factor $g$ [S4, unofficial].
    *   Extinction coefficient $\sigma_t = \sigma_a + \sigma_s$ [S4, unofficial].
*   **Outputs:**
    *   $L'$: Final image with multiple scattering effects [S4, unofficial].

### Data Structures
1.  **Attenuated Image ($L_{\text{at}}$):** Image buffer same resolution as $L$, storing directly transmitted radiance [S4, unofficial].
2.  **Scattered Image ($L_{\text{sc}}$):** Image buffer same resolution as $L$, storing radiance available for scattering [S4, unofficial].
3.  **Mipmap Pyramid (Optional for optimization):** A hierarchy of blurred versions of $L_{\text{sc}}$ at decreasing resolutions to accelerate the convolution [S4, unofficial].

### Steps
1.  **Preprocessing: Decomposition**
    Compute the attenuated and scattered components for each pixel $\mathbf{x}$ using the depth $D(\mathbf{x})$ and original radiance $L(\mathbf{x})$:
    $$ L_{\text{at}}(\mathbf{x}) = \exp(-\sigma_t D(\mathbf{x})) \cdot L(\mathbf{x}) $$
    $$ L_{\text{sc}}(\mathbf{x}) = \exp(-\sigma_a D(\mathbf{x})) \cdot (1 - \exp(-\sigma_s D(\mathbf{x}))) \cdot L(\mathbf{x}) $$
    Note: $L_{\text{at}} + L_{\text{sc}} \neq L$ because absorbed radiance is lost [S4, unofficial].
2.  **PSF Derivation**
    For a collimated beam traveling distance $s$, the spatial spreading is modeled as a Gaussian distribution with standard deviation $W(s)$ [S2][S4, unofficial]:
    $$ W(s) = \sqrt{\frac{1}{2} \left( \frac{2\sigma_a}{3s} + \frac{4}{s^3\sigma_s(1-g)} \right)^{-1}} $$
    Here, $s$ is the distance between two points (typically the depth $D(\mathbf{x})$ for a pixel $\mathbf{x}$) [S4, unofficial].
3.  **Filtering (Convolution)**
    Apply a spatially varying Gaussian blur to $L_{\text{sc}}$ [S4, unofficial]. For each pixel $\mathbf{x}$ in the output, the blurred scattered radiance is the sum of contributions from neighboring pixels $\mathbf{x}'$:
    $$ L'(\mathbf{x}) = L_{\text{at}}(\mathbf{x}) + \sum_{\mathbf{x}'} G_{\mathbf{x}'}(\|\mathbf{x}' - \mathbf{x}\|) L_{\text{sc}}(\mathbf{x}') $$
    Where $G_{\mathbf{x}'}$ is a 2D Gaussian kernel centered at $\mathbf{x}'$ with standard deviation $W(D(\mathbf{x}'))$ [S4, unofficial].
    *Implementation Note:* Direct summation is $O(N^2)$ [S4, unofficial]. To achieve real-time performance, this is typically implemented using Mipmap filtering or separable Gaussian passes where the kernel width varies per pixel [S4, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def gaussian_2d(x, y, sigma):
    """2D Gaussian kernel value at offset (x,y) with standard deviation sigma."""
    return (1.0 / (2.0 * math.pi * sigma**2)) * math.exp(-(x**2 + y**2) / (2.0 * sigma**2))

def apply_spatially_varying_gaussian(image, sigma_map, radius=3):
    """Convolve image with a spatially varying Gaussian defined by sigma_map."""
    H, W, C = len(image), len(image[0]), len(image[0][0])
    out = [[[0.0]*C for _ in range(W)] for _ in range(H)]
    for y in range(H):
        for x in range(W):
            acc = [0.0] * C
            total_weight = 0.0
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < W and 0 <= ny < H:
                        sigma = sigma_map[ny][nx]
                        if sigma <= 0: sigma = 1e-6
                        w = gaussian_2d(dx, dy, sigma)
                        for c in range(C):
                            acc[c] += image[ny][nx][c] * w
                        total_weight += w
            for c in range(C):
                out[y][x][c] = acc[c] / total_weight if total_weight > 0 else 0.0
    return out

def psf_multiple_scattering(L, D, sigma_a, sigma_s, g):
    """
    L: Input image (H, W, 3) rendered in vacuum
    D: Depth buffer (H, W)
    sigma_a: Absorption coefficient
    sigma_s: Scattering coefficient
    g: Anisotropy factor
    Returns: L_prime (H, W, 3)
    """
    H, W, C = len(L), len(L[0]), len(L[0][0])
    sigma_t = sigma_a + sigma_s
    eps = 1e-6

    # Step 1: Preprocessing
    L_at = [[[0.0]*C for _ in range(W)] for _ in range(H)]
    L_sc = [[[0.0]*C for _ in range(W)] for _ in range(H)]
    for y in range(H):
        for x in range(W):
            d = D[y][x]
            at_f = math.exp(-sigma_t * d)
            sc_f = math.exp(-sigma_a * d) * (1.0 - math.exp(-sigma_s * d))
            for c in range(C):
                L_at[y][x][c] = at_f * L[y][x][c]
                L_sc[y][x][c] = sc_f * L[y][x][c]

    # Step 2: PSF width map
    W_map = [[0.0]*W for _ in range(H)]
    for y in range(H):
        for x in range(W):
            s = max(D[y][x], eps)
            term1 = (2.0 * sigma_a) / (3.0 * s)
            term2 = 4.0 / (s**3 * sigma_s * (1.0 - g))
            W_map[y][x] = math.sqrt(0.5 * (term1 + term2)**-1)

    # Step 3: Filtering & Composite
    # Note: Production implementations replace this loop with Mipmap-based filtering [S4, unofficial]
    L_sc_blurred = apply_spatially_varying_gaussian(L_sc, W_map)
    L_prime = [[[0.0]*C for _ in range(W)] for _ in range(H)]
    for y in range(H):
        for x in range(W):
            for c in range(C):
                L_prime[y][x][c] = L_at[y][x][c] + L_sc_blurred[y][x][c]
    return L_prime
```

### Parameters
*   $\sigma_a, \sigma_s, g$: Basic optical properties of the medium used to express the PSF [S2].
*   Typical values depend on the medium (e.g., skin, clouds, smoke) [S2].

### Edge Cases and Pitfalls
*   **Homogeneous Media Only:** The method is designed for homogeneous media [S4, unofficial].
*   **Depth at Zero:** Division by zero in $W(s)$ when $s=0$ [G].
*   **Energy Conservation:** $L_{\text{at}} + L_{\text{sc}} \neq L$ [S4, unofficial].
*   **Backscattering:** The method ignores backscattering [S1].

## Subtopics

### [Narrow beam distribution method](9069-narrow-beam-distribution-method.md)
A screen-space multiple-scattering approximation that filters vacuum-rendered images using a heuristic distribution function derived from the assumption that light remains concentrated in narrow beams. It differs from sibling methods by explicitly modeling the spatial variation of scattering moments for heterogeneous media, though it is generally too slow for real-time performance compared to simpler MIP-map based approaches.

### [PSF Modeling](21315-psf-modeling.md)
PSF Modeling characterizes the spatial response of an imaging system to a point source (Dirac pulse) to quantify image sharpness and reconstruction precision. In tomographic reconstruction, it estimates the precision of computed images.

### [Airlight Point Spread Function (PSF)](23347-airlight-point-spread-function-psf.md)
The Airlight Point Spread Function (PSF) models the angular distribution of scattered light in a participating medium by treating the medium as a blur kernel that modifies incident radiance. It approximates multiple scattering effects in real-time rendering by normalizing radiance into a function of the scattering angle $\gamma$, avoiding costly direct numerical simulation of the radiative transfer equation. This method builds on [PSF-based Multiple Scattering Rendering](1297-psf-based-multiple-scattering-rendering.md) and differs from [Narrow beam distribution method](9069-narrow-beam-distribution-method.md) and [PSF Modeling](21315-psf-modeling.md) by explicitly normalizing radiance by source intensity and distance to isolate the angular scattering profile.

## Operating characteristics
*   **Time Complexity:** Naive filtering is $O(N^2 M^2)$ or $O(N^2 M^4)$ where $N$ is image size and $M$ is kernel size [S4, unofficial]. With Mipmap filtering, it is significantly faster [S4, unofficial]. Measured performance: Path-tracing reference took 15 hours, gathering algorithm took 30 seconds, and enhanced MIP map filtering took 2 milliseconds for a sample image [S4, unofficial].
*   **Memory Complexity:** Requires storage for $L$, $D$, $L_{\text{at}}$, $L_{\text{sc}}$, and potentially Mipmap levels [S4, unofficial].
*   **Strengths:** Real-time performance with Mipmap filtering [S4, unofficial]. Handles spatially varying media and directional effects better than diffusion approximation [S2]. Simple implementation [S4, unofficial].
*   **Limitations:** Assumes homogeneous media; ignores backscattering; not numerically exact, only qualitatively correct [S1][S4, unofficial].
*   **When to use:** Real-time rendering of homogeneous participating media where qualitative multiple scattering is desired [S1][S4, unofficial].
*   **When not to use:** Non-homogeneous media, scenes requiring backscattering, or when numerical accuracy is required [S1][S4, unofficial].

## Background
The method was introduced by Elek et al. in 2013 as a screen-space multiple-scattering approximation [S4, unofficial]. It builds on the mathematical path integration framework introduced by Tesfa [Tes87] and Perez et al. [PAS03] [S2][S3, unofficial]. The core principle that light transport can be formalized as a convolution of incident illumination and the PSF of the medium was developed by Premoˇze et al. [S2][S3, unofficial]. The method was presented as a practical alternative to expensive Monte Carlo and finite element techniques, which can take hours to days to solve [S2].

## Sources
[S1] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26
[S2] PDF Practical Rendering of Multiple Scattering Effects in Participating Media, https://cseweb.ucsd.edu/~ravir/HRPIEG.pdf, fetched 2026-10-28
[S3] PDF Practical Rendering of Multiple Scattering Effects in ParticipatingMedia, https://www.cs.cornell.edu/courses/cs667/2005sp/readings/premoze04.pdf, fetched 2026-10-28 (unofficial)
[S4] PDF Real-Time Light Transport in Analytically Integrable Participating Media, https://cgg.mff.cuni.cz/~tomas/publications/pub-thesis-real-time-scattering/thesis.pdf, fetched 2026-10-29 (unofficial)
