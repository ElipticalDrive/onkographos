# Control Variates for Gradient Variance Reduction

Also called: Gradient control variates, Variance reduction via control variates

## Overview
Control variates for gradient variance reduction is a technique that reduces the variance of gradient estimators in differentiable volume rendering by leveraging the statistical property that the expected gradient of the weight term in the reparameterized estimator is zero [S1]. It sets itself apart from siblings like [Reparameterized Volume Sampling](3309-reparameterized-volume-sampling.md) by explicitly constructing a correlated auxiliary estimator (the control variate) based on the Jacobian weights to cancel out high-frequency noise in the gradient signal, rather than relying solely on importance sampling or path correlation [S1].

## How it works
The method operates on the reparameterized Monte Carlo estimator for the rendering integral $I(\theta) = \int_{\mathcal{X}} f(x, \theta) dx$, where $f$ is the integrand and $\theta$ are scene parameters [S1].

**Inputs and Outputs:**
*   **Inputs:** Scene parameters $\theta$, reference parameters $\theta_0$ (typically the current optimization step or a fixed initialization), sample points $y_i$ drawn from a fixed distribution $p(y)$, transformation $T(y, \theta)$, and integrand $f$ [S1].
*   **Outputs:** An unbiased gradient estimate $\frac{\partial E'}{\partial \theta}$ with reduced variance [S1].

**Data Structures:**
*   **Samples:** Array of $N$ points $y_i \in \mathcal{Y}$ [S1].
*   **Weights:** Array of scalar weights $w_i(\theta)$ for each sample [S1].
*   **Control Parameter:** Scalar $\alpha$ (approximate optimal coefficient) [S1].

**Definitions:**
The reparameterized estimator uses weights $w_i(\theta)$ defined as the ratio of the probability density of the transformed samples at $\theta$ to that at $\theta_0$ [S1]:
$$ w_i(\theta) = \frac{k(T(y_i, \theta), \theta)}{k(T(y_i, \theta_0), \theta_0)} $$
where $k$ is the probability density function associated with the transformation $T$ [S1]. Note that $w_i(\theta_0) = 1$ [S1].

**Steps:**
1.  **Compute Weights:** For each sample $i$, calculate $w_i(\theta)$ using the current parameters $\theta$ and the reference parameters $\theta_0$ [S1].
2.  **Estimate $\alpha$:** Determine the scalar $\alpha$. The optimal $\alpha$ is $-\frac{\text{Cov}(E, F)}{\text{Var}(F)}$, where $E$ is the gradient estimator and $F$ is the control variate estimator [S1]. In practice, $\alpha$ is approximated to be independent of the weights $w_i(\theta)$ to avoid bias, often set close to the average value of $f$ [S1].
3.  **Construct Control Variate Estimator:** Form the modified estimator $E'$ [S1]:
    $$ E' = \frac{1}{N} \sum_{i=1}^N \left[ f(T(y_i, \theta), \theta) w_i(\theta) + \alpha(w_i(\theta) - w_i(\theta_0)) \right] $$
    Since $w_i(\theta_0) = 1$, this simplifies to:
    $$ E' = \frac{1}{N} \sum_{i=1}^N \left[ f(T(y_i, \theta), \theta) w_i(\theta) + \alpha(w_i(\theta) - 1) \right] $$
4.  **Differentiate:** Compute the gradient using automatic differentiation on $E'$ with respect to $\theta$ [S1]:
    $$ \frac{\partial E'}{\partial \theta} = \frac{1}{N} \sum_{i=1}^N \frac{\partial}{\partial \theta} \left[ f(T(y_i, \theta), \theta) w_i(\theta) + \alpha w_i(\theta) \right] $$
    Note that the term $\alpha(w_i(\theta) - 1)$ differentiates to $\alpha \frac{\partial w_i(\theta)}{\partial \theta}$ because $\alpha$ and $1$ are constant with respect to $\theta$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_gradient_control_variate(samples, theta, theta_0, f, T, k_pdf, alpha):
    """
    Computes the gradient of the rendering integral using control variates.
    
    Args:
        samples: List of N random variables y_i from fixed distribution p(y).
        theta: Current scene parameters.
        theta_0: Reference scene parameters (fixed for this estimator).
        f: Integrand function f(x, theta).
        T: Transformation function T(y, theta).
        k_pdf: Function computing the PDF k(x, theta) of the transformation.
        alpha: Scalar control variate coefficient (approximate optimal value).
        
    Returns:
        Gradient estimate dE'/d_theta.
    """
    grad_sum = 0.0
    N = len(samples)
    
    for y_i in samples:
        # Compute transformed point
        x_i = T(y_i, theta)
        
        # Compute weight w_i(theta)
        k_curr = k_pdf(T(y_i, theta), theta)
        k_ref = k_pdf(T(y_i, theta_0), theta_0)
        w_i = k_curr / k_ref
        
        # Compute integrand value
        f_val = f(x_i, theta)
        
        # Compute the term inside the sum for E'
        term = f_val * w_i + alpha * (w_i - 1.0)
        
        # Compute gradient of term with respect to theta
        # In production, automatic differentiation computes this exactly.
        # Here we use a numerical approximation for completeness.
        grad_sum += numerical_gradient(term, theta)
        
    return grad_sum / N

def numerical_gradient(func, params, eps=1e-5):
    """Computes numerical gradient using central differences."""
    grad = [0.0] * len(params)
    for i in range(len(params)):
        params_plus = list(params)
        params_plus[i] += eps
        params_minus = list(params)
        params_minus[i] -= eps
        grad[i] = (func(params_plus) - func(params_minus)) / (2 * eps)
    return grad
```

**Edge Cases and Pitfalls:**
*   **Bias from $\alpha$:** The parameter $\alpha$ must be independent of the weights $w_i(\theta)$ to avoid introducing bias in the gradient of $E'$ [S1]. If $\alpha$ is estimated from the same samples used for the gradient, it may correlate with the weights, violating the unbiasedness property [S1].
*   **Constant Integrand:** If $f(x) = c$ (constant), the variance of the gradient can be completely eliminated if $\alpha = -c$ [S1].
*   **Reference Parameters:** $\theta_0$ is typically set to the current $\theta$ for the primal computation (where $w_i=1$), but for gradient estimation, it serves as a fixed reference to define the weight ratio [S1].

## Subtopics

### Variation Reduction for Gradient Estimators
A technique that reduces variance in gradient estimates by tracing pairs of correlated paths that reuse certain random numbers and combining their estimates using control variates [S1]. It is similar to shift maps [Kettunen et al. 2015; Lehtinen et al. 2013] in sampling correlated paths, and similar to Rousselle et al. [2016] in applying control variates to gradient estimates [S1].

### Neural Control Variates
A method to reduce unbiased variance in parameter Monte Carlo integration by learning functions close to the rendering equation and generating sampling probabilities [S2, unofficial]. The steps are: 1. A neural network learns a function close to the rendering equation [S2, unofficial]. 2. A neural sampler generates sampling probabilities [S2, unofficial]. 3. The neural network infers the solution of the integral equation [S2, unofficial].

## Operating characteristics
*   **Variance Reduction:** Significantly reduces the variance of gradient estimates, particularly when $f$ is a smooth function with small gradients with respect to $\theta$ [S1].
*   **Performance:** Low performance overhead compared to the base reparameterized estimator, as it only requires computing additional weights and a scalar $\alpha$ [S1].
*   **Complexity:** Time complexity is linear in the number of samples $N$, same as the base estimator [G]. Memory complexity is also linear for storing weights [G].
*   **Limitations:** Requires the ability to compute the PDF $k$ of the transformation $T$ and its derivative with respect to $\theta$ [S1]. The optimal $\alpha$ is problem-dependent and requires approximation [S1].

## Background
The method originates from the application of control variates to differentiable rendering, specifically addressing the variance in gradient estimators for reparameterized integrals [S1]. It builds on the observation that the expected gradient of the weight term in the reparameterized estimator is zero [S1]. Related work includes shift maps for gradient-domain rendering [Kettunen et al. 2015; Lehtinen et al. 2013] and the application of control variates to image-space gradients [Rousselle et al. 2016] [S1].

## Sources
[S1] Reparameterizing discontinuous integrands for differentiable rendering, https://doi.org/10.1145/3355089.3356510, fetched 2026-10-26
[S2] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
