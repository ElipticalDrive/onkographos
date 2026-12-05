# VoISDF Sampling Algorithm
Also called: Error-bound based inverse CDF sampling

## Overview
The VoISDF Sampling Algorithm generates a set of sample points along a ray for volume rendering by iteratively refining an initial uniform grid based on a rigorous upper bound of the opacity approximation error [S1, unofficial]. It solves the problem of sub-optimal sampling in neural implicit surface rendering, where naive approximations of the opacity function lead to missed or over-extended density regions, causing incorrect radiance approximations and artifacts [S1, unofficial]. Unlike sibling methods like [Rigidly Transformed Neural Radiance Field (RT-NeRF)](18944-rigidly-transformed-neural-radiance-field-rt-nerf.md) which may rely on random or fixed uniform sampling, this method guarantees that the discretization error of the opacity CDF remains below a threshold $\epsilon$, enabling accurate inverse transform sampling for the final render [S1, unofficial].

## How it works
**Inputs:**
- Ray origin $\mathbf{c}$ and direction $\mathbf{v}$ [S1, unofficial].
- Error threshold $\epsilon > 0$ (typical value: 0.1) [S1, unofficial].
- Density model parameter $\beta$ (typical value: 0.001) [S1, unofficial].
- Maximum ray distance $M$ [S1, unofficial].
- Initial sample count $n$ (typical value: 128) [S1, unofficial].
- Final sample count $m$ (typical value: 64) [S1, unofficial].
- Maximum iterations `max_iter` (value: 5) [S1, unofficial].
- Density network $\sigma(\mathbf{x})$ and Signed Distance Function (SDF) network $d_\Omega(\mathbf{x})$ [S1, unofficial].
- Constant $\alpha$ bounding the Lipschitz constant of $\sigma$ (value not given in sources) [S1, unofficial].

**Outputs:**
- A set of $m$ sample positions $\mathcal{S} = \{s_i\}_{i=1}^m$ along the ray for volume rendering integral approximation and subsequent inverse transform sampling [S1, unofficial].

**Data Structures:**
- $\mathcal{T} = \{t_i\}_{i=1}^k$: A sorted list of sample positions along the ray, where $t_1=0$ and $t_k=M$ [S1, unofficial].
- $\beta_+$: The current effective density parameter used for error bounding, initialized such that the error bound is satisfied [S1, unofficial].

**Formulas:**
1.  **Transparency and Opacity:**
    $$T(t) = \exp\left(-\int_0^t \sigma(\mathbf{x}(s)) ds\right)$$
    $$O(t) = 1 - T(t)$$
    $$\tau(t) = \frac{dO}{dt}(t) = \sigma(\mathbf{x}(t))T(t)$$ [S1, unofficial]

2.  **Rectangle Rule Approximation:**
    For $t \in [t_k, t_{k+1}]$, let $\delta_i = t_{i+1} - t_i$ and $\sigma_i = \sigma(\mathbf{x}(t_i))$.
    $$\hat{R}(t) = \sum_{i=1}^{k-1} \delta_i \sigma_i + (t - t_k) \sigma_k$$ [S1, unofficial]
    $$\widehat{O}(t) = 1 - \exp\left(-\hat{R}(t)\right)$$ [S1, unofficial]

3.  **Distance to Boundary ($d_i^*$):**
    Let $B_i = \{\mathbf{x} \mid \|\mathbf{x} - \mathbf{x}(t_i)\| < |d_i|\}$, where $d_i = d_\Omega(\mathbf{x}(t_i))$.
    $$d_i^* = \min_{\substack{s \in [t_i, t_{i+1}] \\ \mathbf{y} \notin B_i \cup B_{i+1}}} \|\mathbf{x}(s) - \mathbf{y}\|$$ [S1, unofficial]

4.  **Error Bound Components:**
    $$\widehat{E}(t) = \frac{\alpha}{4\beta} \left( \sum_{i=1}^{k-1} \delta_i^2 e^{-\frac{d_i^*}{\beta}} + (t - t_k)^2 e^{-\frac{d_k^*}{\beta}} \right)$$ [S1, unofficial]

5.  **Interval Error Bound:**
    $$\text{Bound}_k = \exp\left(-\hat{R}(t_k)\right) \left( \exp(\widehat{E}(t_{k+1})) - 1 \right)$$ [S1, unofficial]

6.  **Global Error Bound:**
    $$B_{\mathcal{T}, \beta} = \max_{k \in [n-1]} \left\{ \text{Bound}_k \right\}$$
    By convention $\hat{R}(t_0) = 0$ [S1, unofficial].

7.  **Parameter Adjustment (Lemma 2):**
    To satisfy $B_{\mathcal{T}, \beta} \leq \epsilon$ with fixed $n$:
    $$\beta \geq \frac{\alpha M^2}{4(n-1) \log(1 + \epsilon)}$$ [S1, unofficial]

**Steps:**
1.  **Initialize:** Create uniform sample set $\mathcal{T}_0 = \{t_i\}_{i=1}^n$ where $t_k = (k-1) \frac{M}{n-1}$ for $k \in [n]$ [S1, unofficial].
2.  **Initialize $\beta_+$:** Calculate $\beta_+$ using Lemma 2 such that $B_{\mathcal{T}_0, \beta_+} \leq \epsilon$ [S1, unofficial].
3.  **Iterative Refinement:** While $B_{\mathcal{T}, \beta} > \epsilon$ and iteration count < `max_iter`:
    a.  **Upsample:** Add $n$ new samples to $\mathcal{T}$. The number of points added to interval $[t_i, t_{i+1}]$ is proportional to its current error bound $\text{Bound}_i$ [S1, unofficial].
    b.  **Bisection Search:** Use bisection method (max 10 iterations) to find $\beta_* \in (\beta, \beta_+)$ such that $B_{\mathcal{T}, \beta_*} = \epsilon$. Update $\beta_+ \leftarrow \beta_*$ [S1, unofficial].
4.  **Finalize:** Ensure $B_{\mathcal{T}, \beta_+} \leq \epsilon$. Compute the approximated opacity function $\widehat{O}(t)$ using the final $\mathcal{T}$ and $\beta_+$ [S1, unofficial].
5.  **Inverse Sampling:** Generate $m$ final samples $\mathcal{S}$ by performing inverse transform sampling on $\widehat{O}(t)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def voisdf_sampling(c, v, sigma_net, sdf_net, epsilon, beta, M, n_init=128, m_final=64, max_iter=5, alpha=1.0):
    # 1. Initialize uniform samples T_0
    T = [i * M / (n_init - 1) for i in range(n_init)]
    # 2. Initialize beta_plus using Lemma 2
    beta_plus = (alpha * M**2) / (4 * (n_init - 1) * math.log(1 + epsilon))

    for iteration in range(max_iter):
        # 3. Compute global error bound B_{T, beta}
        B_T_beta = compute_global_bound(T, beta, M, c, v, sigma_net, sdf_net, alpha)

        if B_T_beta <= epsilon:
            break

        # 4. Upsample T: add n_init samples proportional to interval bounds
        interval_bounds = []
        for i in range(len(T) - 1):
            bound_i = compute_interval_bound(T, i, beta, M, c, v, sigma_net, sdf_net, alpha)
            interval_bounds.append(bound_i)

        T = upsample_proportional(T, interval_bounds, n_init)

        # 5. Bisection search for beta_* in (beta, beta_plus)
        beta_low, beta_high = beta, beta_plus
        for _ in range(10):
            beta_mid = (beta_low + beta_high) / 2
            if compute_global_bound(T, beta_mid, M, c, v, sigma_net, sdf_net, alpha) <= epsilon:
                beta_high = beta_mid
            else:
                beta_low = beta_mid
        beta_plus = beta_high

    # 6. Compute final approximated opacity function O_hat(t)
    def get_O_hat(t):
        k = find_interval(T, t)
        if k is None:
            k = len(T) - 2
        R_hat = 0.0
        for i in range(k):
            delta = T[i+1] - T[i]
            R_hat += delta * sigma_net(c + T[i] * v)
        delta_curr = t - T[k]
        R_hat += delta_curr * sigma_net(c + T[k] * v)
        return 1.0 - math.exp(-R_hat)

    # 7. Inverse transform sampling for m_final samples
    final_samples = []
    for _ in range(m_final):
        u = random.uniform(0, 1)
        t_low, t_high = 0.0, M
        for _ in range(20):
            t_mid = (t_low + t_high) / 2
            if get_O_hat(t_mid) < u:
                t_low = t_mid
            else:
                t_high = t_mid
        final_samples.append((t_low + t_high) / 2)

    return final_samples

def compute_interval_bound(T, k, beta, M, c, v, sigma_net, sdf_net, alpha):
    # d_i^* calculation is deferred to supplementary material [S1, unofficial]
    d_star = compute_d_star(T, k, sdf_net)
    # Compute R_hat(t_k)
    R_hat_k = 0.0
    for i in range(k):
        delta = T[i+1] - T[i]
        R_hat_k += delta * sigma_net(c + T[i] * v)
    # Compute E_hat(t_{k+1})
    E_hat = 0.0
    for i in range(k):
        delta = T[i+1] - T[i]
        d_i_star = compute_d_star(T, i, sdf_net)
        E_hat += delta**2 * math.exp(-d_i_star / beta)
    delta_curr = T[k+1] - T[k]
    E_hat += delta_curr**2 * math.exp(-d_star / beta)
    E_hat = (alpha / (4 * beta)) * E_hat
    return math.exp(-R_hat_k) * (math.exp(E_hat) - 1)

def compute_global_bound(T, beta, M, c, v, sigma_net, sdf_net, alpha):
    max_bound = 0.0
    for i in range(len(T) - 1):
        bound = compute_interval_bound(T, i, beta, M, c, v, sigma_net, sdf_net, alpha)
        if bound > max_bound:
            max_bound = bound
    return max_bound

def upsample_proportional(T, interval_bounds, n_new):
    total_bound = sum(interval_bounds)
    if total_bound == 0:
        counts = [n_new // (len(interval_bounds) - 1)] * (len(interval_bounds) - 1)
        counts[0] += n_new % (len(interval_bounds) - 1)
    else:
        counts = [max(1, round(n_new * b / total_bound)) for b in interval_bounds]
        diff = n_new - sum(counts)
        for i in range(abs(diff)):
            idx = i % len(counts)
            counts[idx] += 1 if diff > 0 else -1
    new_T = list(T)
    for i, count in enumerate(counts):
        for _ in range(count):
            step = (T[i+1] - T[i]) / (count + 1)
            for j in range(1, count + 1):
                new_T.append(T[i] + j * step)
    new_T.sort()
    return new_T

def find_interval(T, t):
    for i in range(len(T) - 1):
        if T[i] <= t <= T[i+1]:
            return i
    return None

def compute_d_star(T, k, sdf_net):
    # The explicit formula for d_i^* is deferred to the supplementary material [S1, unofficial]
    # Placeholder for geometric minimization over the ray segment
    return 0.0
```

**Edge Cases and Pitfalls:**
-   **Naive Opacity Approximation:** Using a crude approximation of $O$ leads to sub-optimal sample sets that miss or over-extend non-negligible $\tau$ values, causing incorrect radiance approximations and harming the learned density-radiance field decomposition [S1, unofficial].
-   **Artifacts:** Random samples in NeRF cause salt-and-pepper artifacts; fixed uniformly spaced sampling leads to different types of artifacts [S1, unofficial].
-   **SDF Non-differentiability:** The bound relies on the Lipschitz constant of $\sigma$ because $d_\Omega$ is not differentiable everywhere [S1, unofficial].
-   **Parameter Sensitivity:** The value of $\alpha$ is not explicitly given in the sources, which may hinder implementation without further derivation from the supplementary material [S1, unofficial].

## Subtopics

### [Deformable Volume Rendering](16922-deformable-volume-rendering.md)
The parent method that VoISDF extends. VoISDF adds error-bound based sampling to handle deformable scenes.

### [Rigidly Transformed Neural Radiance Field (RT-NeRF)](18944-rigidly-transformed-neural-radiance-field-rt-nerf.md)
A sibling method. RT-NeRF handles rigid transformations, while VoISDF handles deformable ones with more sophisticated sampling.

## Operating characteristics
-   **Time Complexity:** Not given in the sources. [S1, unofficial]
-   **Memory Complexity:** Not given in the sources. [S1, unofficial]
-   **Measured Performance:** The sources do not provide specific benchmark numbers (FPS, resolution) for the sampling algorithm itself, only qualitative comparisons showing fewer artifacts than NeRF [S1, unofficial].
-   **Strengths:** Guarantees opacity approximation error below $\epsilon$. Reduces artifacts compared to random or uniform sampling [S1, unofficial].
-   **Limitations:** Computationally expensive due to repeated error bound calculations and bisection search. Requires access to SDF and density networks [S1, unofficial].
-   **When to use:** When rendering neural implicit surfaces with high accuracy requirements and deformable geometry [S1, unofficial].
-   **When not to use:** When real-time performance is critical and approximate sampling is acceptable [S1, unofficial].

## Background
The VoISDF Sampling Algorithm was introduced in the paper "Volume Rendering of Neural Implicit Surfaces" (VoISDF) [S1, unofficial]. It addresses the limitations of standard NeRF sampling in the context of implicit surfaces, where the density is derived from a Signed Distance Function (SDF) [S1, unofficial]. The method leverages the mathematical properties of SDFs to derive a tight bound on the opacity approximation error, allowing for adaptive sampling that concentrates points where the opacity changes rapidly [S1, unofficial].

## Sources
[S1] Volume Rendering of Neural Implicit Surfaces, https://doi.org/10.48550/arxiv.2106.12052, fetched 2026-10-26 (unofficial)
