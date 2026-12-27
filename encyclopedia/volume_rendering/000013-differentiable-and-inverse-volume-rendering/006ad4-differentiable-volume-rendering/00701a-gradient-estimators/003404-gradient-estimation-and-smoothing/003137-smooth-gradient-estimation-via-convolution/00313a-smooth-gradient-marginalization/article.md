# Smooth Gradient Marginalization

Also called: Marginalization of Gaussian Gradient

## Overview
Smooth Gradient Marginalization is a technique for sampling an $n$-dimensional Gaussian gradient by marginalizing the probability density function (PDF) over all dimensions except the one being differentiated, allowing individual dimension sampling [S1]. It sets itself apart from methods that only blur in the direction of differentiation (such as Fischer and Ritschel [7]) by blurring all dimensions, which is more consistent with higher-order differentials [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** An $n$-dimensional Gaussian function $N(\tau)$ with standard deviation $\sigma$, where $\tau$ is a vector [S1].
*   **Output:** A 1D PDF $p_G(\tau_i)$ for the gradient with respect to a specific dimension $i$, derived from the marginalization of the $n$-dimensional gradient distribution [S1].

**Data Structures:**
*   $\tau$: Vector of size $n$ [S1].
*   $\sigma$: Scalar standard deviation [S1].
*   $N(\tau)$: The $n$-dimensional Gaussian value [S1].
*   $N(\tau_i)$: The 1D Gaussian value for the $i$-th component [S1].

**Formulas:**
The $n$-dimensional Gaussian is defined as the product of 1D Gaussians:
$$ N(\tau) = \prod_{j=1}^{n} N(\tau_j) $$
where $N(\tau_j) = \frac{1}{\sqrt{2\pi}\sigma} e^{-\frac{\tau_j^2}{2\sigma^2}}$ [S1].

The gradient with respect to $\tau_i$ is:
$$ \nabla_i N(\tau) = \frac{\partial N(\tau)}{\partial \tau_i} = -\frac{\tau_i}{\sigma^2} N(\tau_i) \prod_{j \neq i} N(\tau_j) $$
[S1].

To obtain the marginal PDF $p_G(\tau_i)$, we integrate the absolute gradient magnitude over all other dimensions $\tau_{j \neq i}$:
$$ p_G(\tau_i) \propto \int |\nabla_i N(\tau)| d\tau_{j \neq i} $$
[S1].

Since $\nabla_i N(\tau)$ factors into a term depending only on $\tau_i$ and terms depending on $\tau_{j \neq i}$, and the integral of the 1D Gaussian over its domain is 1 (normalized), the integration over $\tau_{j \neq i}$ results in a factor of 1 [S1]. The resulting marginal distribution is proportional to the absolute value of the 1D gradient:
$$ p_G(\tau_i) \propto \left| -\frac{\tau_i}{\sigma^2} N(\tau_i) \right| $$
[S1].

**Hessian Elements:**
The diagonal elements of the Hessian $\nabla^2 N(\tau)_{ii}$ are:
$$ \nabla^2 N(\tau)_{ii} = \frac{\partial^2 N(\tau)}{\partial \tau_i^2} = \left(\frac{\tau_i^2}{\sigma^4} - \frac{1}{\sigma^2}\right) N(\tau) $$
[S1].

The off-diagonal elements $\nabla^2 N(\tau)_{ij}$ for $i \neq j$ are:
$$ \nabla^2 N(\tau)_{ij} = \frac{\tau_i \tau_j}{\sigma^4} N(\tau) $$
[S1].

**Pitfalls:**
*   **Diagonal vs. Off-Diagonal:** The diagonal element of the Hessian is not a special case of the off-diagonal element [S1]. In differentiation, the variable appears twice in the diagonal case ($\frac{d(u^2)}{du} = 2u$), whereas in the off-diagonal case, it appears once ($\frac{d(uv)}{du} = v$) [S1].
*   **Blurring Consistency:** Unlike Fischer and Ritschel [7] who only blur in the direction of differentiation, this method blurs all dimensions to maintain consistency with higher-order differentials [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def smooth_gradient_marginalization(tau, sigma, i):
    """
    Computes the marginal PDF for the gradient with respect to dimension i.
    
    Args:
        tau: Array of n floats representing the input vector.
        sigma: Float, standard deviation of the Gaussian.
        i: Integer, index of the dimension to differentiate.
        
    Returns:
        Float, the unnormalized marginal PDF value for tau[i].
    """
    tau_i = tau[i]
    n_tau_i = gaussian_1d(tau_i, sigma)
    grad_1d = -(tau_i / (sigma ** 2)) * n_tau_i
    return abs(grad_1d)

def gaussian_1d(t, sigma):
    """Standard 1D Gaussian PDF."""
    return (1.0 / (sigma * math.sqrt(2 * math.pi))) * math.exp(-(t ** 2) / (2 * sigma ** 2))
```

## Subtopics

### [Sampling Diagonal of Hessian](6477-sampling-diagonal-of-hessian.md)
A technique for constructing a PDF from the second-order derivative (Hessian) of a Gaussian function, enabling importance sampling of the diagonal elements. It sets itself apart from standard gradient estimators by utilizing curvature information (second derivatives) rather than first-order gradients. It is chosen when higher-order differentiable rendering and optimization are required.

## Operating characteristics
Not given in the sources.

## Background
This method is described in "Stochastic Gradient Estimation for Higher-Order Differentiable Rendering" [S1]. It extends the 1D Gaussian gradient sampling derived by Fischer and Ritschel [7] to $n$ dimensions via marginalization [S1].

## Sources
[S1] Stochastic Gradient Estimation for Higher-Order Differentiable Rendering, https://doi.org/10.1109/iccv51701.2025.02618, fetched 2026-10-29
