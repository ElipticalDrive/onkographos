# Ratio Tracking with Null Scattering

Also called: Novák et al. Transmittance Estimation, Ratio Accumulator, Ratio Tracking, Ratio Tracking Transmittance Estimation, Transmittance Estimation via Null-Scattering

## Overview
Ratio tracking is a Monte Carlo method for estimating transmittance in participating media that avoids the high variance of binary visibility estimators by accumulating a continuous product of null-scattering ratios [S4, S6]. Unlike standard delta tracking, which terminates paths upon real scattering or absorption events, ratio tracking continues sampling along the ray using a majorant extinction, updating the transmittance estimate at every step based on the ratio of null to total extinction [S2, S6]. This method is primarily used to estimate the uncollided radiance term in light transport, serving as a variance-reduced alternative to Russian roulette-based binary transmittance checks [S4].

## How it works
**Inputs and Outputs:**
*   **Input:** A ray segment defined by origin $\mathbf{o}$, direction $\omega$, and parametric bounds $[t_{min}, t_{max}]$; a medium definition providing absorption $\sigma_a(\mathbf{x})$ and scattering $\sigma_s(\mathbf{x})$ coefficients; a majorant extinction $\bar{\mu}_t \ge \max(\sigma_a + \sigma_s)$; and a random number generator.
*   **Output:** An unbiased estimate of the transmittance $T(\mathbf{o}, \mathbf{o} + t_{max}\omega)$ as a continuous value in $[0, 1]$.

**Data Structures:**
*   **Spectrum:** A vector type (typically 3 floats for R, G, B) used to store transmittance and probability density functions (PDFs) to handle chromatic media [S2, S6].
*   **Majorant:** A constant or spatially varying upper bound on the total extinction coefficient $\sigma_t = \sigma_a + \sigma_s$.

**Algorithm Steps:**
1.  **Initialization:** Initialize the transmittance accumulator $T_{ray} = 1.0$ (Spectrum). Initialize rescaled path probabilities for unidirectional sampling $r_l = 1.0$ and for light sampling $r_u = 1.0$. Set current distance $t = t_{min}$ [S6].
2.  **Sampling Loop:** Enter an infinite loop to sample steps along the ray:
    a.  **Distance Sampling:** Sample a tentative distance $t_{step}$ from the majorant distribution. For a constant majorant $\bar{\mu}_t$, sample $t_{step} = -\ln(1 - u) / \bar{\mu}_t$, where $u \sim \text{Uniform}[0,1]$ [S1, S4]. For chromatic media, sample a color channel $c \in \{R, G, B\}$ uniformly, then sample $t_{step}$ using $\bar{\mu}_t[c]$ [S2].
    b.  **Update Position:** Update current position $t \leftarrow t + t_{step}$.
    c.  **Boundary Check:** If $t \ge t_{max}$, the ray segment is fully traversed. Break the loop [S4, S6].
    d.  **Evaluate Medium:** At position $\mathbf{x}_t = \mathbf{o} + t\omega$, evaluate the medium properties $\sigma_a(\mathbf{x}_t)$ and $\sigma_s(\mathbf{x}_t)$. Compute the null-scattering coefficient $\sigma_n(\mathbf{x}_t) = \max(0, \bar{\mu}_t - \sigma_a(\mathbf{x}_t) - \sigma_s(\mathbf{x}_t))$ [S6].
    e.  **Compute PDF:** Calculate the PDF of the majorant sampling at the current point. For monochromatic or channel-specific sampling, $pdf = T_{maj} \cdot \bar{\mu}_t$. For chromatic sampling, the effective PDF used for estimation is the average of the channel PDFs: $pdf = \frac{1}{3} \sum_{c} T_{maj}[c] \cdot \bar{\mu}_t[c]$ [S2, S6]. Note: $T_{maj}$ represents the transmittance of the majorant up to the current point, often handled via normalization [S6].
    f.  **Update Accumulators:**
        *   Update transmittance: $T_{ray} \leftarrow T_{ray} \cdot \frac{\sigma_n(\mathbf{x}_t)}{pdf} \cdot T_{maj}$ [S6].
        *   Update rescaled path probability (light sampling): $r_u \leftarrow r_u \cdot \frac{\sigma_n(\mathbf{x}_t)}{pdf} \cdot T_{maj}$ [S6].
        *   Update rescaled path probability (directional sampling): $r_l \leftarrow r_l \cdot \frac{\bar{\mu}_t}{pdf} \cdot T_{maj}$ [S6].
        *   *Note:* To prevent numerical overflow, divide $T_{ray}$, $r_l$, and $r_u$ by $\max(\bar{\mu}_t)$ whenever $\sigma_n > 0$ (i.e., a null scattering event occurred) [S2, S6].
    g.  **Russian Roulette:** Compute the test value $T_r = T_{ray} / \text{Average}(r_l + r_u)$. If $\max(T_r) < 0.05$, terminate with probability $q=0.75$ (set $T_{ray}=0$) or survive with probability $1-q$ (divide $T_{ray}$ by $1-q$) [S6]. This prevents unbounded loops in low-extinction regions while maintaining unbiasedness [S6].
3.  **Final Segment:** After the loop, update the accumulators for the final segment from the last sampled point to $t_{max}$ by multiplying by $\frac{T_{maj}(t_{max})}{T_{maj}[0]}$ [S6].
4.  **Return:** Return $T_{ray}$ as the transmittance estimate [S4, S6].

**Formulas:**
The transmittance estimate is a running product of null-scattering ratios [S5]:
$$ \langle \text{Tr}(x, y) \rangle = \prod_{j=1}^{m-1} \frac{\mu_n(x_j)}{\mu_t} = \prod_{j=1}^{m-1} \frac{\mu_t - \mu_r(x_j)}{\mu_t} $$
where $\mu_t$ is the combined extinction (majorant), $\mu_r$ is the real extinction, and $m$ is the number of steps [S5].

**Parameters:**
*   **Majorant ($\bar{\mu}_t$):** Must be $\ge \sigma_a + \sigma_s$ everywhere. Tighter bounds reduce variance but increase computation [S1].
*   **Termination Threshold:** 0.05 for Russian roulette [S6].
*   **Survival Probability:** 0.75 (termination probability) [S6].
*   **Max Null Collisions:** 1000 (to prevent infinite loops due to numerical error) [S2].

**Edge Cases and Pitfalls:**
*   **Non-bounding Majorant:** If $\bar{\mu}_t < \sigma_r(\mathbf{x})$, the term $\frac{\mu_t - \mu_r(x_j)}{\mu_t}$ becomes negative, causing transmittance estimates to flip signs and variance to explode [S5]. If $\sigma_r > 2\bar{\mu}_t$, variance becomes unbounded [S5].
*   **Numerical Instability:** Without normalization, transmittance and PDF values can blow up because $\sigma_n$ can be large. Dividing by $\max(\sigma_m)$ upon null hits is required [S2].
*   **Russian Roulette Tuning:** Setting survival probability equal to transmittance effectively reverts the method to binary delta tracking, losing the variance reduction benefits [S6].

## Subtopics

### [Real-scattering vertex connection with ratio tracking](1766-real-scattering-vertex-connection-with-ratio-tracking.md)
This method estimates transmittance between two points in a participating medium using ratio tracking to connect real-scattering vertices in a path integral framework. Unlike delta tracking which terminates on collision, ratio tracking continues until the endpoint is reached, accumulating a product of ratios. It is chosen when connecting vertices in null-scattering path tracing to avoid binary visibility artifacts.

### [Weighted Next-Fight Estimator](9226-weighted-next-fight-estimator.md)
A Monte Carlo method for estimating transmittance by modifying the Radiative Transfer Equation to account for losses and a point source of unit radiance. It explicitly adds an underestimated uncollided contribution at each collision point and uses null collision sampling to correct for the initial underestimation. It is used when next-event estimation is required in conjunction with delta tracking.

### [AdaptiveRatioTracking](23126-adaptiveratiotracking.md)
An importance-sampled variant of ratio tracking that decouples the medium's combined free-flight distribution from the sampling distribution. It uses a proxy for the null-free-flight distribution to favor larger free-flight distances, addressing the suboptimal variance of traditional ratio tracking which samples proportional to the total extinction. It is chosen when the medium has highly varying extinction coefficients that make standard majorant sampling inefficient.

### Homogenized Next Event Estimation (Exponential Integrator)
A method to estimate transmittance for next event estimation by solving an ODE derived from the transmittance definition, avoiding unbiased estimation of exponentials [S2]. It transforms the transmittance ODE $\frac{dT}{dt'} = -\sigma_t T$ into $\frac{d}{dt'} \tilde{T} = \sigma_n \tilde{T}$ using homogenization [S2]. It is used when unbiased estimation of $\exp(\int \sigma_t)$ is required, as $E[\exp(X)] \neq \exp(E[X])$ [S2].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of majorant steps. $N$ depends on the ratio of the majorant to the average extinction.
*   **Memory Complexity:** $O(1)$ per ray, excluding medium storage.
*   **Performance:** Reduces variance significantly compared to binary delta tracking, especially in heterogeneous media [S3, unofficial][S4]. However, it increases the number of scattering events per path because paths are not terminated on absorption, leading to slower rendering times if Russian roulette is not used [S3, unofficial].
*   **Strengths:** Unbiased, low-variance estimator for transmittance; handles heterogeneous media efficiently; avoids binary visibility noise [S4, S6].
*   **Limitations:** Sensitive to non-bounding majorants; requires careful tuning of Russian roulette parameters; chromatic handling adds complexity [S2, S5].
*   **When to Use:** When estimating transmittance in heterogeneous participating media with high variance in binary methods.
*   **When Not to Use:** When the majorant is significantly non-bounding ($\sigma_r > 2\bar{\mu}_t$) or when computational budget is extremely tight and variance is acceptable.

## Background
Ratio tracking was originally analyzed by Cramer in 1978 and reinvented by Novák et al. in 2014 for rendering heterogeneous volumes [S8]. It was introduced as a variance reduction technique for transmittance estimation, replacing the binary Russian roulette approach of standard delta tracking with a continuous product of ratios [S3, unofficial][S4]. It is widely used in modern path tracers for volume rendering, particularly in conjunction with null-scattering formulations [S6][S7, unofficial].

## Sources
[S1] Inverse Rendering for Tomographic Volumetric Additive Manufacturing, https://zenodo.org/records/15737945, fetched 2026-10-26
[S2] PDF Volumetric Path Tracing - University of California, San Diego, https://cseweb.ucsd.edu/~tzli/cse272/wi2023/homework2.pdf, fetched 2026-10-30
[S3] Volumetric Rendering using Path Tracing, https://zydak.github.io/Clouds/index.html, fetched 2026-10-27 (unofficial)
[S4] Light Transport II: Volume Rendering / Sampling Volume Scattering, https://www.pbr-book.org/3ed-2018/Light_Transport_II_Volume_Rendering/Sampling_Volume_Scattering.html, fetched 2026-10-28
[S5] Progressive null-tracking for volumetric rendering, https://www.yiningkarlli.com/projects/progressivenulltracking/progressivenulltracking.pdf, fetched 2026-10-29
[S6] 14.2 Volume Scattering Integrators, https://pbr-book.org/4ed/Light_Transport_II_Volume_Rendering/Volume_Scattering_Integrators, fetched 2026-10-29
[S7] A Null-Scattering Path Integral Formulation of Light Transport, https://www.scribd.com/document/1067625811/A-Null-scattering-Path-Integral-Formulation-of-Light-Transport, fetched 2026-10-29 (unofficial)
[S8] PDF Spectral and Decomposition Tracking for Rendering Heterogeneous Volumes, https://media.disneyanimation.com/uploads/production/publication_asset/158/asset/SpectralAndDecompositionTracking.pdf, fetched 2026-10-30
