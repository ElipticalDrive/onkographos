# Path Integral Framework

Also called: Path Space Formulation, Veach's path-integral formulation, Path Integral Formulation of the Rendering Equation

## Overview
The Path Integral Framework expresses light transport in participating media as a non-recursive integral over the space of all possible light paths, converting the recursive rendering equation into a form suitable for Monte Carlo integration [S2][S6, unofficial]. It solves the problem of computing pixel intensity by summing the contributions of every path connecting a light source to the camera, explicitly handling multiple scattering events in volumes [S3]. It sets itself apart from recursive methods by treating the entire light transport history as a single high-dimensional integral, allowing for the unification of surface and volume interactions under a single measure [S2, S3].

## How it works
**Inputs and Outputs**
*   **Input:** Scene geometry (surfaces $\mathcal{M}$), participating media properties (scattering coefficient $\sigma_s$, extinction coefficient $\sigma_t$, phase function $\rho_p$), light source emission $L_e$, and camera response $W_e$ [S2, S3].
*   **Output:** Pixel intensity $I$ [S2, S3].

**Data Structures**
A path $\bar{\mathbf{x}}$ is represented as an ordered sequence of vertices $\bar{\mathbf{x}} = (\mathbf{x}_0, \mathbf{x}_1, \dots, \mathbf{x}_k)$, where $k \ge 1$ is the number of segments [S2, S3].
*   $\mathbf{x}_0$: Vertex on a light source [S2, S3].
*   $\mathbf{x}_k$: Vertex on the camera sensor [S2, S3].
*   $\mathbf{x}_i$ ($0 < i < k$): Intermediate vertices, which may lie on surfaces or within participating media [S2, S3].
*   Each vertex $\mathbf{x}_i$ contains spatial coordinates $\mathbf{p}_i$ and, if on a surface, a normal $\mathbf{n}_i$ [G].

**Formulas**
The pixel intensity $I$ is the integral of the measurement contribution function $f(\bar{\mathbf{x}})$ over the path space $\mathcal{P}$ [S2, S3]:
$$ I = \int_{\mathcal{P}} f(\bar{\mathbf{x}}) d\mu(\bar{\mathbf{x}}) $$
where $d\mu(\bar{\mathbf{x}})$ is the differential path measure, a product of area measures for surface vertices and volume measures for medium vertices [S2, S3].

The measurement contribution function is defined as [S2, S3]:
$$ f(\bar{\mathbf{x}}) = L_e(\mathbf{x}_0) T(\bar{\mathbf{x}}) W_e(\mathbf{x}_k) $$
where:
*   $L_e(\mathbf{x}_0)$ is the emitted radiance from the light source vertex [S2, S3].
*   $W_e(\mathbf{x}_k)$ is the camera sensor response function at the final vertex [S2, S3].
*   $T(\bar{\mathbf{x}})$ is the path throughput, representing the attenuation and scattering along the path [S2, S3].

The path throughput $T(\bar{\mathbf{x}})$ is the product of geometry terms, transmittance terms, and scattering functions for each segment and vertex [S2, S3]:
$$ T(\bar{\mathbf{x}}) = \left[ \prod_{i=0}^{k-1} G(\mathbf{x}_i, \mathbf{x}_{i+1}) T_i(\mathbf{x}_i, \mathbf{x}_{i+1}) \right] \left[ \prod_{i=1}^{k-1} \rho(\mathbf{x}_i) \right] $$

The geometry term $G(\mathbf{x}, \mathbf{y})$ for a segment between vertices $\mathbf{x}$ and $\mathbf{y}$ is [S3]:
$$ G(\mathbf{x}, \mathbf{y}) = V(\mathbf{x}, \mathbf{y}) \frac{D(\mathbf{x} \rightarrow \mathbf{y}) D(\mathbf{y} \rightarrow \mathbf{x})}{\|\mathbf{x} - \mathbf{y}\|^2} $$
where:
*   $V(\mathbf{x}, \mathbf{y})$ is the binary visibility function (1 if unobstructed, 0 otherwise) [S3].
*   $\|\mathbf{x} - \mathbf{y}\|$ is the Euclidean distance between vertices [S3].
*   $D(\mathbf{x} \rightarrow \mathbf{y})$ accounts for surface orientation if $\mathbf{x}$ is on a surface:
    $$ D(\mathbf{x} \rightarrow \mathbf{y}) = \begin{cases} 1 & \text{if } \mathbf{x} \text{ is in a medium} \\ \mathbf{n}_{\mathbf{x}} \cdot \boldsymbol{\omega}_{\mathbf{x}\mathbf{y}} & \text{if } \mathbf{x} \text{ is on a surface} \end{cases} $$
    where $\mathbf{n}_{\mathbf{x}}$ is the surface normal at $\mathbf{x}$ and $\boldsymbol{\omega}_{\mathbf{x}\mathbf{y}} = \frac{\mathbf{y} - \mathbf{x}}{\|\mathbf{y} - \mathbf{x}\|}$ is the unit direction vector [S3].

The scattering function $\rho(\mathbf{x}_i)$ at an intermediate vertex $\mathbf{x}_i$ depends on its location [S3]:
$$ \rho(\mathbf{x}_i) = \begin{cases} \rho_s(\mathbf{x}_{i-1} \rightarrow \mathbf{x}_i \rightarrow \mathbf{x}_{i+1}) & \text{if } \mathbf{x}_i \text{ is on a surface} \\ \rho_p(\mathbf{x}_{i-1} \rightarrow \mathbf{x}_i \rightarrow \mathbf{x}_{i+1}) \sigma_s(\mathbf{x}_i) & \text{if } \mathbf{x}_i \text{ is in a medium} \end{cases} $$
where:
*   $\rho_s$ is the bidirectional scattering distribution function (BSDF) [S3].
*   $\rho_p$ is the phase function [S3].
*   $\sigma_s(\mathbf{x}_i)$ is the scattering coefficient at $\mathbf{x}_i$ [S3].

**Steps**
1.  **Sample Path:** Generate a random path $\bar{\mathbf{x}}$ from a probability density function $p(\bar{\mathbf{x}})$ on the path space $\mathcal{P}$ [S7]. This involves sampling vertices sequentially from light to camera, handling surface intersections and medium interactions [G].
2.  **Compute Throughput:** Calculate $T(\bar{\mathbf{x}})$ by iterating through all segments $i=0 \dots k-1$ and intermediate vertices $i=1 \dots k-1$, computing $G$, $T_i$, and $\rho$ as defined above [S2, S3].
3.  **Compute Contribution:** Calculate $f(\bar{\mathbf{x}}) = L_e(\mathbf{x}_0) T(\bar{\mathbf{x}}) W_e(\mathbf{x}_k)$ [S2, S3].
4.  **Estimate:** Estimate the integral using Monte Carlo averaging:
    $$ I \approx \frac{1}{N} \sum_{n=1}^{N} \frac{f(\bar{\mathbf{x}}^{(n)})}{p(\bar{\mathbf{x}}^{(n)})} $$
    where $N$ is the number of samples [S7].

**Parameters**
*   $N$: Number of Monte Carlo samples [S7].
*   $k$: Path length (number of segments), where $k \ge 1$ [S2, S3].

**Edge Cases and Pitfalls**
*   **Infinite Dimensionality:** The path space is infinite-dimensional, making the differential measure $\mathcal{D}x$ complex and non-intuitive [S5].
*   **Visibility:** $V(\mathbf{x}, \mathbf{y})$ is a binary function (1 if unobstructed, 0 otherwise) [S3].
*   **Heterogeneous Media:** Sampling paths in heterogeneous media requires careful handling of the transmittance $T_i(\mathbf{x}_i, \mathbf{x}_{i+1})$, which cannot always be computed analytically [S3].

## Subtopics

### [Surrounding Path Contribution (WKB Expansion)](1300-surrounding-path-contribution-wkb-expansion.md)
Approximates the path integral by evaluating contributions around the Most Probable Path (MPP) using a WKB expansion, rather than stochastic sampling. It differs from Null-Scattering by deterministically weighting nearby paths with a Gaussian distribution derived from curvature, suitable for homogeneous media where blurring is dominant.

### [Null-Scattering Path Integral Framework](3070-null-scattering-path-integral-framework.md)
Reformulates light transport by including fictitious "null-scattering" events in a homogeneous majorant medium. This allows unbiased estimation in heterogeneous media where standard transmittance sampling is difficult, treating absorption, real scattering, and null scattering as mutually exclusive events.

### [Metropolis Light Transport for Participating Media](8722-metropolis-light-transport-for-participating-media.md)
Extends MLT to participating media using Markov Chain Monte Carlo (MCMC) mutations to explore complex path spaces (e.g., volume caustics). It differs from standard path tracing by distributing paths proportionally to their contribution, handling inhomogeneous media with minimal memory but being view-dependent.

### [Monte Carlo Integration](9784-monte-carlo-integration.md)
The numerical engine for the path integral, estimating integrals via I.I.D. samples with $O(1/\sqrt{N})$ convergence independent of dimensionality. It enables progressive rendering for volumes, contrasting with deterministic DVR.

### [Non-exponential path integral](14524-non-exponential-path-integral.md)
Models light transport with spatial correlations (non-exponential decay) by computing the ensemble average of throughput over stochastic medium realizations. It retains the physical density field $\sigma(\mathbf{x})$ while correcting transmittance statistics, differing from classical exponential models and null-scattering methods.

### [Transient Path Integral](23731-transient-path-integral.md)
Extends the path integral to include a temporal dimension, integrating over path space and time delays to simulate time-of-flight phenomena. It explicitly accounts for finite light propagation time, allowing resolution of photon arrival times.

### Monte Carlo Estimator for Refractive Radiative Transfer
An approximation of the path integral using Monte Carlo sampling for refractive media. Paths are sampled from a distribution $p(\cdot)$ on path space $\mathcal{P}$, and the intensity is estimated as $I \approx \sum_{n=1}^N \frac{f(\bar{\mathbf{x}}^{(n)})}{p(\bar{\mathbf{x}}^{(n)})}$ [S7].

## Operating characteristics

## Background
The Path Integral Framework was introduced by Veach in 1997 for surface rendering and extended to participating media by Pauly et al. in 2000 [S2][S4, unofficial]. It derives from the von Neumann series expansion of the recursive rendering equation, transforming it into a non-recursive integral over path space [S6, unofficial]. It is widely used in physics-based rendering [S4, unofficial].

## Sources
[S1] Self-Calibrating, Fully Differentiable NLOS Inverse Rendering, https://doi.org/10.1145/3610548.3618140, fetched 2026-10-27
[S2] Unifying points, beams, and paths in volumetric light transport simulation, https://doi.org/10.1145/2601097.2601219, fetched 2026-10-30
[S3] Efficient Hardware Acceleration of Robust Volumetric Light Transport Simulation, https://doi.org/10.1111/cgf.14802, fetched 2026-10-27
[S4] Path-Space Differentiable Rendering, https://core.ac.uk/download/541724175.pdf, fetched 2026-10-29 (unofficial)
[S5] PDF Practical Rendering of Multiple Scattering Effects in Participating Media, https://cseweb.ucsd.edu/~ravir/HRPIEG.pdf, fetched 2026-10-28
[S6] PDF A null-scattering path integral formulation of light transport, https://steven.schuerstedt.com/wp-content/uploads/2020/10/schuerstedt.pdf, fetched 2026-10-29 (unofficial)
[S7] Path tracing estimators for refractive radiative transfer, https://doi.org/10.1145/3414685.3417793, fetched 2026-10-29
