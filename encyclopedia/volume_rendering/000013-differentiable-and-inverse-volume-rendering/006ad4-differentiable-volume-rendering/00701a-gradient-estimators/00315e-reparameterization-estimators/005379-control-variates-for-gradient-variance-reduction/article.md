# Control Variates for Gradient Variance Reduction

Also called: Gradient control variates, Variance reduction via control variates

## Overview
Control variates for gradient variance reduction is a technique that reduces the variance of gradient estimators in differentiable volume rendering by exploiting the statistical property that the expected gradient of the weight term in a reparameterized estimator is zero [S1]. It sets itself apart from sibling methods like [Reparameterized Volume Sampling](3309-reparameterized-volume-sampling.md) by explicitly constructing a correlated auxiliary estimator (the gradient of the weights) to subtract noise from the primary gradient estimate, rather than relying solely on importance sampling or path correlation [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** Scene parameters $\theta$ (e.g., density, color), base samples $y_i \sim p(y)$ independent of $\theta$, transformation $T(y, \theta)$, function $f(T(y_i, \theta), \theta)$, and a control variate parameter $\alpha$ [S1].
- **Outputs:** An unbiased gradient estimate $\frac{\partial E'}{\partial \theta}$ [S1].

**Data Structures:**
- **Base Samples:** Array of $N$ samples $y_i$ drawn from $p(y)$ [S1].
- **Weights:** Array of $N$ scalar weights $w_i(\theta)$ [S1].
- **Function Values:** Array of $N$ values $f(T(y_i, \theta), \theta)$ [S1].

**Definitions:**
The weight term for sample $i$ is defined as:
$$ w_i(\theta) = \frac{k(T(y_i, \theta), \theta)}{k(T(y_i, \theta_0), \theta_0)} $$
where $k$ is the probability density function of the transformed samples, and $\theta_0$ is a fixed reference parameter value [S1].

**Steps:**
1. **Compute Weights:** For each sample $i \in \{1, \dots, N\}$, compute the weight $w_i(\theta)$ using the current parameters $\theta$ and the fixed reference parameters $\theta_0$ [S1].
2. **Compute Function Values:** Evaluate the integrand $f(T(y_i, \theta), \theta)$ for each sample [S1].
3. **Construct Control Variate Estimator:** Form the auxiliary estimator $F$ whose gradient is correlated with the primary gradient [S1]. The expected value of the gradient of $F$ is zero [S1]:
   $$ \frac{\partial F}{\partial \theta} = \frac{1}{N} \sum_{i=1}^N \frac{\partial w_i(\theta)}{\partial \theta} $$
4. **Determine $\alpha$:** Select a scalar $\alpha$ that is independent of the weights $w_i(\theta)$ to avoid bias [S1]. The optimal $\alpha$ is $-\frac{\text{Cov}(E, F)}{\text{Var}(F)}$, but in practice, an approximate value (e.g., related to the average value of $f$) is used [S1].
5. **Compute Improved Estimator:** Construct the improved estimator $E'$ by adding the control variate term:
   $$ E' = \frac{1}{N} \sum_{i=1}^N \left[ f(T(y_i, \theta), \theta) w_i(\theta) + \alpha(w_i(\theta) - w_i(\theta_0)) \right] $$
   Note that $w_i(\theta_0) = 1$ by definition, so the term simplifies to $\alpha(w_i(\theta) - 1)$ [S1].
6. **Differentiate:** Compute the gradient of $E'$ with respect to $\theta$ using reverse-mode automatic differentiation:
   $$ \frac{\partial E'}{\partial \theta} = \frac{1}{N} \sum_{i=1}^N \frac{\partial}{\partial \theta} \left[ f(T(y_i, \theta), \theta) w_i(\theta) + \alpha w_i(\theta) \right] $$
   This combines the gradient of the primary term and the control variate term [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_gradient_control_variate(f, T, k, y_samples, theta, theta_0, alpha):
    """
    Computes the gradient of the rendering integral using control variates.
    
    Args:
        f: Function evaluating the integrand f(T(y, theta), theta).
        T: Transformation function T(y, theta).
        k: PDF function k(T(y, theta), theta).
        y_samples: List of base samples y_i.
        theta: Current scene parameters.
        theta_0: Fixed reference parameters.
        alpha: Control variate coefficient (independent of weights).
        
    Returns:
        Gradient estimate dE'/d_theta.
    """
    N = len(y_samples)
    grad_sum = zeros_like(theta)
    
    for i in range(N):
        y_i = y_samples[i]
        
        # Precompute constant denominator for this sample
        x_i_0 = T(y_i, theta_0)
        k_ref_i = k(x_i_0, theta_0)
        
        # Define the combined term inside the gradient sum
        # Term = f(T(y_i, theta), theta) * w_i(theta) + alpha * w_i(theta)
        # where w_i(theta) = k(T(y_i, theta), theta) / k_ref_i
        def integrand(theta):
            x_i = T(y_i, theta)
            k_curr = k(x_i, theta)
            w_i = k_curr / k_ref_i
            return f(x_i, theta) * w_i + alpha * w_i
            
        # Reverse-mode automatic differentiation [G]
        grad_sum += grad(integrand, theta)
        
    return grad_sum / N
```

**Edge Cases and Pitfalls:**
- The parameter $\alpha$ must be independent of the weights $w_i(\theta)$ to avoid introducing bias in the gradient of $E'$ [S1].
- If $f(x) = c$ (constant), the variance of the gradient can be completely eliminated if $\alpha = -c$ [S1].
- The method relies on the smoothness of $f$ with respect to $\theta$ for effective variance reduction [S1].
- Precision issues may arise near domain boundaries or when $k$ approaches zero; guard against division by zero [G].

## Subtopics

### Variation Reduction for Gradient Estimators
A technique that reduces variance in gradient estimates by tracing pairs of correlated paths that reuse certain random numbers and combining their estimates using control variates [S1]. It is similar to shift maps [Kettunen et al. 2015; Lehtinen et al. 2013] in sampling correlated paths and similar to Rousselle et al. [2016] in applying control variates to gradient estimates [S1].

### Neural Control Variates
A method to reduce unbiased variance in parameter Monte Carlo integration by learning functions close to the rendering equation and generating sampling probabilities using a neural network [S2, unofficial]. The steps are: 1. A neural network learns a function close to the rendering equation [S2, unofficial]. 2. A neural sampler generates sampling probabilities [S2, unofficial]. 3. The neural network infers the solution of the integral equation [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$ per pixel, where $N$ is the number of samples [S1]. The overhead is minimal as it only requires computing an additional gradient term for the weights [S1].
- **Memory Complexity:** Not given in the sources.
- **Performance:** Significant variance reduction can be achieved with low performance overhead [S1]. For constant functions, variance can be reduced to zero [S1].
- **Strengths:** Effective for smooth functions; low computational overhead; unbiased [S1].
- **Limitations:** Requires computing gradients of the weights; optimal $\alpha$ is problem-dependent and hard to estimate accurately without bias [S1].
- **When to use:** When the integrand $f$ is smooth with small gradients with respect to $\theta$ [S1].
- **When not to use:** When $f$ is highly discontinuous or when computing gradients of weights is prohibitively expensive [S1].

## Background
The method originates from the application of control variates to differentiable rendering, specifically in the context of reparameterization estimators [S1]. It builds on the observation that the expected gradient of the weight term in a reparameterized estimator is zero [S1]. The technique was introduced in "Reparameterizing discontinuous integrands for differentiable rendering" [S1]. Neural control variates extend this concept by using neural networks to learn the control variate function [S2, unofficial].

## Sources
[S1] Reparameterizing discontinuous integrands for differentiable rendering, https://doi.org/10.1145/3355089.3356510, fetched 2026-10-26
[S2] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
