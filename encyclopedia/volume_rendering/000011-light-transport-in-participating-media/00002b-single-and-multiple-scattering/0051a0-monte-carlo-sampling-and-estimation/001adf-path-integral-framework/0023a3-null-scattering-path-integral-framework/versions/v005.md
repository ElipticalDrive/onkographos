# Null-Scattering Path Integral Framework

Also called: Null-scattering path integral, Null-Scattering Path Integral Formulation, Path Integral with Null Scattering, Null-Scattering Framework

## Overview
The Null-Scattering Path Integral Framework reformulates light transport in participating media as a Monte Carlo integration over a path space that explicitly includes fictitious "null-scattering" events [S3, S4]. It solves the problem of rendering heterogeneous media where the standard extinction transmittance cannot be sampled analytically, by replacing it with a combined transmittance derived from a majorant medium [S3]. Unlike the classical path integral formulation which considers only real scattering and requires explicit transmittance evaluation, this method treats absorption, real scattering, and null scattering as mutually exclusive events in a homogeneous majorant, enabling unbiased estimation via Multiple Importance Sampling (MIS) [S1, S4].

## How it works
The method expresses the pixel measurement $I$ as an integral over a generalized path space $\mathcal{P}$ that accommodates surface interactions, real volume scattering, and null scattering [S3, S4].

### Inputs and Outputs
*   **Inputs**: Scene geometry (surfaces $\mathcal{A}$), participating media properties (absorption $\mu_a$, scattering $\mu_s$, phase function $\rho_m$), camera configuration, and light sources. [S3, S4]
*   **Outputs**: Pixel measurement $I$, estimated as the sample mean of path contributions.

### Data Structures
The path space is defined by the union of manifolds:
$$ \mathcal{P} = \bigcup_{k=1}^{\infty} (\mathcal{A} \cup \mathcal{V} \cup \mathcal{V}_\delta)^{k+1} $$
where:
*   $\mathcal{A}$ is the surface manifold. [S3]
*   $\mathcal{V}$ is the scene volume for real scattering. [S3]
*   $\mathcal{V}_\delta$ is a copy of $\mathcal{V}$ for null-scattering vertices [S3, S4].

A path $\bar{\mathbf{x}}$ is a sequence of vertices $x_0, \dots, x_k$. [S3, S4] Each vertex $x_i$ has a type:
*   $x_i \in \mathcal{A}$: Surface vertex.
*   $x_i \in \mathcal{V}$: Real volume vertex.
*   $x_i \in \mathcal{V}_\delta$: Null-scattering volume vertex [S3, S4].

The differential measure $d\bar{\mathbf{x}}$ is the product of vertex measures:
$$ d\bar{\mathbf{x}} = \prod_{i=0}^k dx_i $$
where:
$$ dx_i = \begin{cases} dA(x_i) & \text{if } x_i \in \mathcal{A} \\ dV(x_i) & \text{if } x_i \in \mathcal{V} \\ dV_\delta(x_i) & \text{if } x_i \in \mathcal{V}_\delta \end{cases} $$
The measure for null-scattering vertices is constrained to the line segment between the preceding and succeeding real-scattering vertices using a Dirac delta distribution:
$$ dV_\delta(x_i) = d\delta_{x_i^{r-} \rightarrow x_i^{r+}}(x_i) $$
where $x_i^{r-}$ and $x_i^{r+}$ are the nearest real-scattering vertices before and after $x_i$ in the path [S3, S4].

Alternatively, paths can be indexed by a configuration vector $\mathbf{c} \in \{0, 1, 2\}^n$, where $0$ denotes surface, $1$ denotes real volume, and $2$ denotes null-scattering volume [S1]. The set of paths for a configuration $\mathbf{c}$ is:
$$ \mathcal{P}_n^{\mathbf{c}} = \prod_{i=1}^n \begin{cases} \mathcal{A} & \text{if } c_i = 0 \\ \mathcal{V} & \text{if } c_i = 1 \\ \mathcal{V}_\emptyset & \text{if } c_i = 2 \end{cases} $$
The total path space is the union over all configurations: $\mathcal{P}_n = \bigcup_{\mathbf{c} \in \{0,1,2\}^n} \mathcal{P}_n^{\mathbf{c}}$ [S1].

### Parameters
*   **Majorant Extinction $\mu_t$**: A constant upper bound on the total extinction $\mu_a(x) + \mu_s(x)$ for all $x$ in the medium. [S2, S4]
*   **Null Density $\mu_n(x)$**: A fictitious density defined as $\mu_n(x) = \mu_t - (\mu_a(x) + \mu_s(x))$. This ensures the combined extinction is constant $\mu_t$ [S2, S4].
*   **Albedos**: $\alpha_a(x) = \mu_a(x)/\mu_t$, $\alpha_s(x) = \mu_s(x)/\mu_t$, $\alpha_n(x) = \mu_n(x)/\mu_t$ [S2].

### Formulas
The pixel measurement is:
$$ I = \int_{\mathcal{P}} f(\bar{\mathbf{x}}) \, d\bar{\mathbf{x}} $$
The measurement contribution function $f(\bar{\mathbf{x}})$ for a path of length $k$ is [S3, S4]:
$$ f(\bar{\mathbf{x}}) = W_e(x_0, \omega_{x_1 x_0}) \cdot \left( \prod_{i=0}^{r-1} G(x_{r_i}, x_{r_{i+1}}) \right) \cdot \left( \prod_{i=0}^{k-1} \bar{T}(x_i, x_{i+1}) \right) \cdot \left( \prod_{i=1}^{k-1} \rho(\omega_{x_i x_{i-1}}, x_i, \omega_{x_{i+1} x_i}) \right) \cdot L_e(x_k, \omega_{x_k x_{k-1}}) $$
where:
*   $r_i$ are the indices of real-scattering vertices in the path, with $x_0 \equiv x_{r_0}$ (camera) and $x_k \equiv x_{r_r}$ (light) [S4].
*   $W_e$ is the camera weight (e.g., pixel area, lens weight). [S3, S4]
*   $\bar{T}(x, y) = e^{-\mu_t \|x - y\|}$ is the **combined transmittance**, analytically evaluable because $\mu_t$ is constant [S2, S4].
*   $G(x, y)$ is the geometry term evaluated **only** between real-scattering vertices:
    $$ G(x, y) = \frac{D(x, \omega_{xy}) V(x, y) D(y, \omega_{yx})}{\|x - y\|^2} $$
    where $V(x, y)$ is binary visibility, and $D(x, \omega)$ is the geometric factor:
    $$ D(x, \omega) = \begin{cases} |n(x) \cdot \omega| & \text{if } x \in \mathcal{A} \\ 1 & \text{if } x \in \mathcal{V} \end{cases} $$
*   $\rho$ is the generalized scattering term:
    $$ \rho(\omega, x, \omega') = \begin{cases} \rho_s(\omega, x, -\omega') & \text{if } x \in \mathcal{A} \\ \mu_s(x) \rho_m(\omega, x, \omega') & \text{if } x \in \mathcal{V} \\ \mu_n(x) H(\omega \cdot \omega') & \text{if } x \in \mathcal{V}_\delta \end{cases} $$
    where $H$ is the Heaviside function enforcing the ordering of null vertices along the line segment [S3, S4].
*   $L_e$ is the emitted radiance term:
    $$ L_e(x, \omega) = \begin{cases} L_e(x, \omega_{xy}) & \text{if } x \in \mathcal{A} \\ \mu_a(x) L_e(x, \omega_{xy}) & \text{if } x \in \mathcal{V} \end{cases} $$

### Steps
The Monte Carlo estimator for a path $\bar{\mathbf{x}}$ is:
$$ \hat{P}(\bar{\mathbf{x}}) = \frac{f(\bar{\mathbf{x}})}{p(\bar{\mathbf{x}})} $$
where $p(\bar{\mathbf{x}})$ is the probability of sampling the path with respect to the generalized path space measure [S1].

A common implementation is **Null-Scattering Volumetric Path Tracing** [S1, S4]:
1.  **Ray Generation**: Shoot a ray from the camera pixel into the scene. [G]
2.  **Distance Sampling**: Sample a distance $t$ to the next collision event from the current position $x$ using the majorant distribution $p(t) = \mu_t e^{-\mu_t t}$. [S2]
3.  **Event Selection**: At the sampled point $y = x + t\omega$, determine the interaction type based on albedos:
    *   Real Scattering with probability $\alpha_s(y) = \mu_s(y)/\mu_t$. [S2]
    *   Absorption with probability $\alpha_a(y) = \mu_a(y)/\mu_t$. [S2]
    *   Null Scattering with probability $\alpha_n(y) = \mu_n(y)/\mu_t$. [S2]
4.  **Interaction Handling**:
    *   If **Absorption**: Terminate the path. [S2]
    *   If **Null Scattering**: The ray continues in the same direction $\omega$. [S2] The vertex is added to the path as a null-scattering vertex $x_i \in \mathcal{V}_\delta$. [S3] The throughput is multiplied by $\alpha_n(y)$. [S2] The path continues from $y$.
    *   If **Real Scattering**: The vertex is added as a real-scattering vertex $x_i \in \mathcal{V}$. [S1] The throughput is multiplied by $\alpha_s(y)$. [S2] Sample a new direction $\omega'$ from the phase function $\rho_m$. [S2] Update the path vertex.
5.  **Throughput Accumulation**: For each step, multiply the path throughput by the combined transmittance $\bar{T}(x, y)$ between the previous and current vertex. [S3, S4]
6.  **Termination**: If the path hits a surface, handle surface scattering/emission. If the path escapes the medium or is terminated by Russian Roulette, stop. [G]
7.  **Estimation**: Accumulate the weighted path contribution to the pixel. [G]

### Edge Cases and Pitfalls
*   **Majorant Tightness**: $\mu_t$ must be a tight upper bound. If $\mu_t$ is too loose, $\alpha_n$ becomes large, leading to many null-scattering events and high variance [S2].
*   **Vertex Ordering**: Null-scattering vertices must be ordered along the line segment between real-scattering events. This is enforced by the Heaviside function $H(\omega \cdot \omega')$ in $\rho$ or by the Dirac measure constraint [S3, S4].
*   **Heterogeneity**: The method requires $\mu_a(x)$ and $\mu_s(x)$ to be known at any point $x$ to compute $\mu_n(x)$ and the albedos [S2].

## Subtopics

### [Null-Scattering Volumetric Path Tracing](3829-null-scattering-volumetric-path-tracing.md)
Null-scattering volumetric path tracing is an unbiased Monte Carlo method for rendering participating media that eliminates the need to evaluate transmittance or invert density functions. It solves the radiative transfer equation by sampling distances from a homogeneous majorant medium, treating absorption, scattering, and fictitious "null-scattering" as mutually exclusive events. Unlike standard analog methods that require explicit transmittance evaluation or equiangular sampling, this approach transforms the problem into a pure integral equation over the majorant, allowing the use of delta tracking.

## Operating characteristics
*   **Time Complexity**: The expected number of steps per path is proportional to the optical thickness of the medium divided by the real scattering albedo. High null-scattering rates (loose majorant) increase the number of steps without contributing to the final image, increasing variance and computation time [S2].
*   **Memory Complexity**: Depends on the path length and scene representation. The path integral formulation itself does not require storing the entire path space, only the current path during sampling [S1].
*   **Strengths**: Enables unbiased rendering of general heterogeneous media without requiring analytic transmittance evaluation. Facilitates the use of Multiple Importance Sampling (MIS) by providing a unified framework for different sampling strategies (e.g., delta tracking, equiangular sampling) [S3, S4].
*   **Limitations**: Requires a known bounding majorant $\mu_t$. Performance degrades if the medium density varies significantly and a tight majorant is difficult to compute [S2].
*   **When to Use**: When rendering heterogeneous participating media where transmittance cannot be sampled analytically, or when combining multiple sampling strategies via MIS [S3, S4].
*   **When Not to Use**: For homogeneous media where standard analytic transmittance sampling is efficient and simpler [S2].

## Background
The null-scattering path integral formulation was introduced by Miller et al. [2019] [S3, S4]. It builds upon the null-collision technique [Kutz et al. 2017; Miller et al. 2019] [S3]. The method addresses the limitations of classical path integrals in heterogeneous media by incorporating fictitious scattering events to homogenize the extinction coefficient [S3]. It allows existing unbiased heterogeneous media rendering methods, such as delta tracking, to be described as direct Monte Carlo estimators with known sampling PDFs, facilitating their combination via MIS [S4].

## Sources
[S1] Light Transport II: Volume Rendering / The Equation of Transfer, https://pbr-book.org/4ed/Light_Transport_II_Volume_Rendering/The_Equation_of_Transfer.html, fetched 2026-10-27
[S2] Progressive null-tracking for volumetric rendering, https://www.yiningkarlli.com/projects/progressivenulltracking/progressivenulltracking.pdf, fetched 2026-10-29
[S3] PDF A null-scattering path integral formulation of light transport, https://cs.dartmouth.edu/~wjarosz/publications/miller19null.pdf, fetched 2026-10-29
[S4] PDF A null-scattering path integral formulation of light transport, https://blogs.autodesk.com/media-and-entertainment/wp-content/uploads/sites/162/s2019_null_path_formulation_rev2.pdf, fetched 2026-10-29
