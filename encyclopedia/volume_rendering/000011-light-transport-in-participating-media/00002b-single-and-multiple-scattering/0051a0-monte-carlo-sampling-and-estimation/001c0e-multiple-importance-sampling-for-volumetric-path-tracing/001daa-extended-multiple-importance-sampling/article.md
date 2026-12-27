# Extended Multiple Importance Sampling

Also called: MIS for different dimensional spaces

## Overview
Extended Multiple Importance Sampling (Extended MIS) is a framework for combining estimators of integrals defined on spaces of different dimensions, such as standard path sampling and extended-space density estimators [S1]. It solves the problem of variance reduction in volumetric path tracing when mixing unbiased path contributions with biased density estimates that operate on higher-dimensional spaces [S1]. Unlike standard MIS, which requires all strategies to sample from the same domain, Extended MIS derives a balance heuristic that accounts for the additional integration over the kernel support inherent in extended-space techniques [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** $n$ sampling techniques; $u$ regular techniques ($1 \leq i \leq u$) sampling from domain $\mathcal{D}_x$; $n-u$ extended techniques ($u < i \leq n$) sampling from $\mathcal{D}_x \times \mathcal{D}_{y_i}$; $n_i$ samples per technique $i$ [S1].
*   **Outputs:** Combined estimator value $F^C$ and weights $\tilde{w}_i$ [S1].

**Data Structures:**
*   **Technique Index:** Integer $i \in [1, n]$ [S1].
*   **Sample Index:** Integer $j \in [1, n_i]$ [S1].
*   **Regular Sample:** $X_{i,j} \in \mathcal{D}_x$ [S1].
*   **Extended Sample:** $(X_{i,j}, Y_{i,j}) \in \mathcal{D}_x \times \mathcal{D}_{y_i}$ [S1].
*   **Contribution Function:** $f_i(x)$ for regular; $f_i(x, y_i)$ for extended [S1].
*   **PDF:** $p_i(x)$ for regular; $p_i(x, y_i)$ for extended [S1].
*   **Kernel:** $K_i(x, y_i)$ for extended techniques [S1].
*   **Helper Function:** $h_i(x, y_i) = f_i(x, y_i) / K_i(x, y_i)$ [S1].

**Numbered Steps:**

1.  **Define the Extended Combined Estimator:**
    Compute the combined estimator $F^C$ as the sum of contributions from all techniques and samples [S1]:
    $$
    F^C = \sum_{i=1}^n \frac{1}{n_i} \sum_{j=1}^{n_i} F_{i,j}^C
    $$
    where the term $F_{i,j}^C$ is defined as [S1]:
    $$
    F_{i,j}^C = w_i(X_{i,j}) \frac{f_i(X_{i,j}, Y_{i,j})}{p_i(X_{i,j}, Y_{i,j})}
    $$
    For regular techniques ($1 \leq i \leq u$), the term uses $F_{i,j} = w_i(X_{i,j}) \frac{f_i(X_{i,j})}{p_i(X_{i,j})}$ [S1]. For extended techniques ($u < i \leq n$), the term uses the extended space formulation $F_{i,j}^E$ [S1].

2.  **Compute Theoretical Weights (Extended Balance Heuristic):**
    Determine the optimal weight $\tilde{w}_i(x)$ for a point $x$ by minimizing variance [S1]:
    $$
    \tilde{w}_i(x) = \frac{n_i / \kappa_i(x)}{\sum_{k=1}^n n_k / \kappa_k(x)}
    $$
    where $\kappa_i(x)$ is defined as [S1]:
    $$
    \kappa_i(x) = \begin{cases} 
    \frac{f_i^2(x)}{p_i(x)} & \text{if } 1 \leq i \leq u \\
    \int_{\mathcal{D}_{y_i}} \frac{f_i^2(x, y_i)}{p_i(x, y_i)} dy_i & \text{if } u < i \leq n
    \end{cases}
    $$
    For extended techniques, $\kappa_i(x)$ includes an integral over the kernel support $\mathcal{D}_{y_i}$ to account for the variance contribution of MC sampling over that domain [S1].

3.  **Approximate $\kappa_i(x)$ for Extended Techniques:**
    The exact integral in $\kappa_i(x)$ is impractical to evaluate [S1]. Assume $h_i(x, y_i)$ and $p_i(x, y_i)$ are constant within the kernel support $K_i$ [S1]. Let $y_i^*$ be a representative sample (e.g., the actual photon location) [S1]. The approximation is [S1]:
    $$
    \kappa_i(x) \approx \frac{h_i^2(x, y_i^*)}{p_i(x, y_i^*)} \int_{\mathcal{D}_{y_i}} K_i^2(x, y_i) dy_i
    $$
    Substitute $h_i(x, y_i^*) = f_i(x, y_i^*) / K_i(x, y_i^*)$ [S1].

4.  **Simplify Weights for Implementation:**
    Assume $h_i(x, y_i^*) \approx f(x)$, where $f(x)$ is the true integrand value at $x$ [S1]. This assumption causes the $h_i$ and $f$ terms to cancel out in the weight ratio [S1]. Define a practical weight term $\tilde{w}_i'(x, y_i^*)$ [S1]:
    $$
    \tilde{w}_i'(x, y_i^*) = \frac{n_i p_i'(x, y_i^*)}{\sum_{k=1}^n n_k p_k'(x, y_k^*)}
    $$
    The effective term $p_i'(x, y_i^*)$ is defined as [S1]:
    $$
    p_i'(x, y_i^*) = \begin{cases} 
    p_i(x) & \text{if } 1 \leq i \leq u \\
    \frac{p_i(x, y_i^*)}{\int_{\mathcal{D}_{y_i}} K_i^2(x, y_i) dy_i} & \text{if } u < i \leq n
    \end{cases}
    $$
    In practice, for extended techniques, $y_i^*$ is set to the actual realization of the random variable (e.g., photon location) [S1]. For regular techniques, $y_i^*$ is irrelevant as $p_i'$ depends only on $x$ [S1].

5.  **Final Estimator Evaluation:**
    For each sample $j$ of technique $i$, compute the weight $\tilde{w}_i'$ using the sample's $x$-coordinate and the appropriate $p_i'$ [S1]. Multiply the raw contribution of the sample by this weight and sum all weighted contributions [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extended_mis_combine(techniques, samples_per_technique):
    """
    Combines contributions from regular and extended sampling techniques using Extended MIS.
    
    Args:
        techniques: List of technique objects. Each has:
            - is_extended: bool
            - pdf(x, y=None): returns p_i(x) or p_i(x, y)
            - kernel_integral_sq(x): returns integral of K_i^2 over D_yi for extended techniques.
            - contribution(x, y=None): returns f_i(x) or f_i(x, y).
        samples_per_technique: List of lists. samples_per_technique[i] contains n_i samples.
                 For regular techniques (i < u), sample is a point x.
                 For extended techniques (i >= u), sample is a tuple (x, y).
                 
    Returns:
        float: The combined estimator value F^C.
    """
    n = len(techniques)
    n_i_list = [len(s) for s in samples_per_technique]
    
    # Step 1: Compute p_i' for each technique at a representative x
    # For regular techniques, x is arbitrary (e.g., first sample's x).
    # For extended techniques, x is the sample's x-coordinate.
    p_prime = []
    for i in range(n):
        if n_i_list[i] == 0:
            p_prime.append(0.0)
            continue
        if techniques[i].is_extended:
            x_sample, y_sample = samples_per_technique[i][0]
            int_k_sq = techniques[i].kernel_integral_sq(x_sample)
            if int_k_sq == 0.0:
                p_prime.append(0.0)
            else:
                p_prime.append(techniques[i].pdf(x_sample, y_sample) / int_k_sq)
        else:
            x_sample = samples_per_technique[i][0]
            p_prime.append(techniques[i].pdf(x_sample))
            
    # Step 2: Compute denominator D = sum_{k=1}^n n_k * p_k'
    denominator = sum(n_i_list[k] * p_prime[k] for k in range(n))
    
    if denominator == 0.0:
        return 0.0
        
    # Step 3: Compute weights and sum contributions
    total = 0.0
    for i in range(n):
        n_i = n_i_list[i]
        if n_i == 0:
            continue
            
        weight_i = (n_i * p_prime[i]) / denominator
        
        for sample in samples_per_technique[i]:
            if techniques[i].is_extended:
                x_sample, y_sample = sample
                f_val = techniques[i].contribution(x_sample, y_sample)
                p_val = techniques[i].pdf(x_sample, y_sample)
            else:
                x_sample = sample
                f_val = techniques[i].contribution(x_sample)
                p_val = techniques[i].pdf(x_sample)
                
            if p_val == 0.0:
                continue
                
            raw_estimator = f_val / p_val
            total += (1.0 / n_i) * weight_i * raw_estimator
            
    return total
```

**Parameters:**
*   $n$: Total number of sampling techniques [S1].
*   $u$: Number of regular sampling techniques ($1 \leq i \leq u$) [S1].
*   $n-u$: Number of extended space sampling techniques ($u < i \leq n$) [S1].
*   $n_i$: Number of samples for technique $i$ [S1].

**Edge Cases and Pitfalls:**
*   **Kernel Integral Zero:** If $\int K_i^2 = 0$, the weight calculation divides by zero. Guard against this [S1].
*   **PDF Zero:** If $p_i(x, y_i) = 0$, the raw estimator is undefined. Guard against division by zero [S1].
*   **Approximation Validity:** The approximation $h_i(x, y_i^*) \approx f(x)$ assumes the contribution function and PDF are constant within the kernel support [S1].
*   **Dimension Mismatch:** Standard MIS cannot be applied directly because extended techniques integrate over $\mathcal{D}_{y_i}$, changing the effective dimension of the estimator [S1].

## Operating characteristics
*   **Time Complexity:** Linear in the number of samples $n_i$ and techniques $n$ [S1]. The approximation avoids the expensive integration over $\mathcal{D}_{y_i}$ during runtime by precomputing or caching $\int K_i^2$ [S1].
*   **Strengths:** Allows combining unbiased path tracing with biased density estimators without reformulating all estimators to the same space [S1]. Provides provably good weights [S1].
*   **When to Use:** When combining estimators of integrals on spaces of different dimensions, such as standard path sampling and extended-space density estimators [S1].
*   **When Not to Use:** When all techniques operate on the same space (use standard MIS) [S1].

## Background
Extended Multiple Importance Sampling was introduced in the paper "Unifying points, beams, and paths in volumetric light transport simulation" [S1]. It extends the MIS framework to handle estimators on spaces of different dimensions, specifically addressing the integration over kernel supports in photon and beam density estimators [S1]. Prior work [Hachisuka et al. 2012; Georgiev et al. 2012] reformulated estimators to the same space; Extended MIS avoids this by extending the heuristic directly [S1].

## Sources
[S1] Unifying points, beams, and paths in volumetric light transport simulation, https://doi.org/10.1145/2601097.2601219, fetched 2026-10-30
