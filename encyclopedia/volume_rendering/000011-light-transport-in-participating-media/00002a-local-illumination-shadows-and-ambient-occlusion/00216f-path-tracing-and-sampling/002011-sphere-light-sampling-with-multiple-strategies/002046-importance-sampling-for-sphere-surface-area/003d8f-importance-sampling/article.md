# Importance Sampling

Also called: Importance Sampling for Sphere Surface Area > Importance Sampling

## Overview
Importance sampling is a Monte Carlo integration technique designed to reduce estimation error when the integrand $f$ exhibits high variance, such as ranges including both extremely low and high values [S1, unofficial]. It accelerates convergence by sampling from a probability density function (PDF) $\mu$ that approximates the shape of $f$, rather than using a uniform distribution [S2, unofficial]. Unlike uniform sampling, which treats all regions equally, this method focuses computational effort on areas contributing significantly to the integral [S2, unofficial].

## How it works
**Inputs:**
- $f(x)$: The integrand function to be evaluated.
- $\mu(x)$: The importance sampling PDF, chosen to be similar to $|f(x)|$ [S1, unofficial].
- $N$: The number of samples.

**Outputs:**
- $I_{est}$: The estimated value of the integral $I = \int f(x) dx$.

**Data Structures:**
- Array of $N$ independent and identically distributed (I.I.D.) random samples $\{u_i\}_{i=1}^N$ drawn from $\mu$ [S1, unofficial].

**Steps:**
1. Generate $N$ I.I.D. samples $u_i$ from the PDF $\mu$ [S1, unofficial].
2. Evaluate the integrand $f(u_i)$ for each sample [G].
3. Evaluate the PDF $\mu(u_i)$ for each sample [G].
4. Compute the estimator using the formula:
   $$ I_{est} = \frac{1}{N} \sum_{i=1}^N \frac{f(u_i)}{\mu(u_i)} $$

**Formulas:**
The estimator is defined as:
$$ I \approx \frac{1}{N} \sum_{i=1}^N \frac{f(u_i)}{\mu(u_i)} \quad [S1, unofficial] $$
where $1/\mu(u_i)$ is the correction factor [S1, unofficial].

The estimator is unbiased because:
$$ \mathbb{E} \left[ \frac{1}{N} \sum_{i=1}^N \frac{f(u_i)}{\mu(u_i)} \right] = \frac{1}{N} \sum_{i=1}^N \int_0^1 \frac{f(u)}{\mu(u)} \cdot \mu(u) du = I \quad [S1, unofficial] $$

In the ideal case where $p(x) = c f(x)$, the variance becomes zero [S2, unofficial].

**Parameters:**
- $\mu$: A general PDF used to sample random variables. It should be chosen to be similar to $f$ to minimize estimation error [S1, unofficial].

**Edge Cases and Pitfalls:**
- If $\mu(x) = 0$ where $f(x) \neq 0$, the estimator is undefined. The support of $\mu$ must cover the support of $f$ [G].
- If $\mu$ is a poor approximation of $f$, variance may remain high or increase compared to uniform sampling [G].
- If $\mu$ is difficult to sample from or evaluate, the method may become impractical [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def importance_sampling(f, mu_pdf, mu_cdf_inv, N):
    """
    Estimate the integral of f using importance sampling with PDF mu.
    
    Args:
        f: Function to integrate.
        mu_pdf: PDF function for mu.
        mu_cdf_inv: Inverse CDF function for mu. Sampling from an arbitrary PDF 
                    requires inverting its CDF (standard inverse transform sampling) [G].
        N: Number of samples.
        
    Returns:
        Estimated integral value.
    """
    total = 0.0
    for _ in range(N):
        u = random.uniform(0.0, 1.0)
        u_i = mu_cdf_inv(u)
        
        mu_val = mu_pdf(u_i)
        if mu_val == 0.0:
            continue
            
        total += f(u_i) / mu_val
    return total / N
```

## Subtopics

### [Multiple Importance Sampling](9699-multiple-importance-sampling.md)
Combines estimates from multiple sampling strategies to reduce variance when no single PDF adequately matches the integrand. Unlike standard importance sampling, MIS allows several specialized PDFs to be used simultaneously, weighting each sample to keep the combined estimator unbiased.

### [Importance Sampling for Specular Term](15996-importance-sampling-for-specular-term.md)
Computes the specular term in the Neural Direct and Joint Inverse Rendering forward model using Monte Carlo integration with importance sampling. It accelerates convergence by sampling light directions according to a PDF derived from the GGX microfacet distribution and geometric factors, rather than uniform hemisphere sampling.

## Operating characteristics
- **Convergence Rate:** Monte Carlo integration generally converges at a rate of $O(1/\sqrt{N})$ regardless of dimension [S2, unofficial]. Importance sampling accelerates this by reducing the variance constant [S2, unofficial].
- **Variance:** In the ideal case where the PDF $p(x)$ is proportional to the integrand $f(x)$, the variance is zero [S2, unofficial].
- **Strengths:** Significantly reduces estimation error for functions with high dynamic range or sharp peaks compared to uniform sampling [S1, unofficial].
- **Limitations:** Requires constructing a PDF $\mu$ that closely matches $f$. If $\mu$ is difficult to sample from or evaluate, the method may become impractical [G].

## Background
The concept is rooted in Monte Carlo integration, which exploits the similarity between deterministic integrals and the expectation of random variables [S1, unofficial]. While uniform sampling is acceptable for well-behaved functions, it suffers from slow convergence for functions with extreme variations [S1, unofficial]. Importance sampling addresses this by choosing a suitable sampling strategy to accelerate computation [S2, unofficial].

## Sources
[S1] Accelerating Inverse Rendering By Using a GPU and Reuse of Light Paths, https://doi.org/10.48550/arxiv.2110.00085, fetched 2026-10-26 (unofficial)
[S2] PDF A null-scattering path integral formulation of light transport, https://steven.schuerstedt.com/wp-content/uploads/2020/10/schuerstedt.pdf, fetched 2026-10-29 (unofficial)
