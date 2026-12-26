# Transient Progressive Photon Beams Convergence Analysis

Also called: Asymptotic Analysis of Transient Progressive Photon Beams, TPPB Convergence

## Overview
This method provides the theoretical foundation for optimizing the convergence rate of the radiance estimator in Transient Progressive Photon Beams [S1]. It analyzes the asymptotic behavior of the estimator's variance and bias to derive the optimal parameters that minimize the Asymptotic Mean Squared Error (AMSE) [S1]. It sets itself apart from its sibling [Transient Progressive Photon Beams](8973-transient-progressive-photon-beams.md) by providing the mathematical proof for why specific parameter schedules ($\alpha=2/3, \beta_T=1/2$) are chosen, rather than just describing the algorithmic steps [S1].

## How it works
The analysis decomposes the Mean Squared Error (MSE) of the radiance estimator $\hat{L}_n$ after $n$ iterations into variance and bias components, then optimizes the kernel evolution parameters to minimize the asymptotic limit of this error [S1].

### Inputs and Outputs
*   **Inputs**: The iteration count $n$, the variance decay parameter $\alpha$, and the kernel bandwidth decay parameter $\beta_T$ [S1].
*   **Outputs**: The optimal parameter values $\alpha^*$ and $\beta_T^*$ that minimize the AMSE, and the resulting convergence rate [S1].

### Data Structures and Variables
The analysis relies on the following symbolic variables [S1]:
*   $\hat{L}_n$: The radiance estimator at iteration $n$ [S1].
*   $\Psi$: The photon weight or throughput factor [S1].
*   $\epsilon_j$: The error term introduced at iteration $j$ [S1].
*   $\mathcal{T}_j$: The kernel bandwidth at iteration $j$ [S1].
*   $R_{bj}$: The kernel radius at iteration $j$ [S1].
*   $\mathcal{T}_1, R_{b1}$: Initial kernel bandwidth and radius [S1].
*   $B(x, y)$: The Beta function [S1].
*   $E[\cdot]$: Expectation operator [S1].
*   $\text{Var}[\cdot]$: Variance operator [S1].

### Formulas and Derivation

**1. Variance Decomposition**
Assuming the random variables $\Psi$ and $\epsilon_j$ are independent, the variance of the estimator is modeled as [S1]:

$$
\text{Var}[\hat{L}_n] = \frac{1}{n} \text{Var}[\Psi L] + \frac{1}{n^2} \sum_{j=1}^n \text{Var}[\Psi \epsilon_j]
$$

Expanding the second term using independence yields [S1]:

$$
\text{Var}[\hat{L}_n] = \frac{1}{n} \text{Var}[\Psi L] + \text{Var}[\Psi] \frac{1}{n^2} \sum_{j=1}^n \text{Var}[\epsilon_j] + \text{E}[\Psi]^2 \frac{1}{n^2} \sum_{j=1}^n \text{Var}[\epsilon_j] + \text{Var}[\Psi] \frac{1}{n^2} \sum_{j=1}^n \text{E}[\epsilon_j]^2 \quad (36)
$$

**2. Variance Approximation**
Following established techniques, the variance of the error term at iteration $n$ is approximated as a function of the first iteration's variance [S1]:

$$
\text{Var}[\epsilon_n] \approx \frac{\text{Var}[\epsilon_1]}{(2 - \alpha)n^\alpha} = O(n^{-\alpha}) \quad (37)
$$

Substituting this into the variance decomposition and applying asymptotic simplifications yields the asymptotic variance of the estimator [S1]:

$$
\text{Var}[\mathcal{L}_n] \approx \frac{1}{n} \text{Var}[\Psi L] + \text{E}[\Psi^2] \text{Var}[\epsilon_1] \approx \frac{1}{n} \text{Var}[\Psi L] + \frac{\text{Var}[\epsilon_1]}{(2 - \alpha)n^\alpha} = O(n^{-1}) + O(n^{-\alpha}) = O(n^{-\alpha}) \quad (38)
$$

**3. Kernel Evolution**
The kernel bandwidth $\mathcal{T}_j$ and radius $R_{bj}$ evolve according to the following schedules, where $B(\alpha, j)$ is the Beta function [S1]:

$$
\mathcal{T}_j = \mathcal{T}_1(j \alpha B(\alpha, j))^{-\beta_{\mathcal{T}}} \quad (39)
$$

$$
R_{bj} = R_{b1}(j \alpha B(\alpha, j))^{-\beta_{Rb}} \quad (40)
$$

**4. Bias Analysis**
The expected error $E[\epsilon_j]$ at iteration $j$ is modeled as a function of initial kernel parameters and constants $E[\Phi], p_{R_b}, C_T^{ij}, C_1^{ij}$ [S1]:

$$
E[\epsilon_j] = E[\Phi]p_{R_b}C_T^{ij}\mathcal{T}_1^{-\alpha}\Theta(j^{-\alpha})^{-2\beta_T} + E[\Phi]p_TC_1^{ij}R_b^2\Theta(j^{-\alpha})^{-2\beta_{Rb}} + E[\Phi]C_T^{ij}C_1^{ij}\mathcal{T}_1^{-\alpha}R_b^2\Theta(j^{-\alpha})^{-2(\beta_T+\beta_{Rb})} \quad (41)
$$

Using the summation property $\sum_{j=1}^n \Theta(j^x) = O(n^{1+x})$, the asymptotic bias $E[\epsilon_n]$ is derived [S1]:

$$
E[\epsilon_n] = O(n^{1-\alpha})^{-2\beta_T} + O(n^{1-\alpha})^{-2\beta_{Rb}} + O(n^{1-\alpha})^{-2(\beta_T + \beta_{Rb})}
$$

By applying the constraint $\beta_{Rb} = 1 - \beta_T$, this simplifies to [S1]:

$$
E[\epsilon_n] = O(n^{1-\alpha})^{-2\beta_T} + O(n^{1-\alpha})^{2\beta_T - 2} \quad (42)
$$

**5. AMSE Optimization**
The Asymptotic Mean Squared Error (AMSE) is the sum of asymptotic variance and squared bias [S1]:

$$
AMSE(\hat{L}_n) = O(n^{-\alpha}) + \left( O(n^{1-\alpha})^{-2\beta_T} + O(n^{1-\alpha})^{2\beta_T - 2} \right)^2 \quad (43)
$$

To minimize AMSE, we first optimize $\beta_T$ [S1]. Since the variance term is independent of $\beta_T$, we differentiate the bias term in Eq. 42 with respect to $\beta_T$, apply asymptotic simplifications, and equate to zero [S1]. This yields the optimal bandwidth decay parameter [S1]:

$$
\beta_T = 1/2
$$

Substituting $\beta_T = 1/2$ into Eq. 43 yields [S1]:

$$
AMSE(\hat{L}_n) = O(n^{-\alpha}) + O(n^{-2(1-\alpha)}) \quad (44)
$$

Finally, we optimize $\alpha$ [S1]. The optimal convergence rate is achieved when the variance and bias terms decay at the same rate, or by balancing the exponents [S1]. The analysis identifies the optimal parameters as [S1]:

$$
\alpha = 2/3, \quad \beta_T = 1/2
$$

Resulting in the optimal convergence rate [S1]:

$$
AMSE(\hat{L}_n) = O(n^{-2/3}) \quad (45)
$$

### Pseudocode
The following Python-like pseudocode calculates the optimal parameters and convergence rate based on the derived formulas [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def beta_function(x, y):
    """Computes the Beta function B(x, y) = Gamma(x) * Gamma(y) / Gamma(x + y)."""
    return math.gamma(x) * math.gamma(y) / math.gamma(x + y)

def compute_amse(n, alpha, beta_T):
    """Computes the asymptotic AMSE using Eq. 43 and Eq. 44 [S1]."""
    var_term = 1.0 / (n ** alpha)
    bias_term = (n ** (1 - alpha)) ** (-2 * beta_T) + (n ** (1 - alpha)) ** (2 * beta_T - 2)
    return var_term + bias_term ** 2

def analyze_tppb_convergence():
    """Derives optimal parameters by following the analytical steps [S1]."""
    # Step 1: Optimize beta_T
    # Variance is independent of beta_T [S1].
    # Differentiating bias term in Eq. 42 w.r.t beta_T and equating to zero yields beta_T = 1/2 [S1].
    beta_T_opt = 0.5
    
    # Step 2: Optimize alpha
    # Substitute beta_T = 1/2 into Eq. 43 to get Eq. 44: AMSE = O(n^-alpha) + O(n^-2(1-alpha)) [S1].
    # Balancing the exponents minimizes the dominant error term [S1].
    alpha_opt = 2.0 / 3.0
    
    # Step 3: Calculate final convergence rate
    # With alpha = 2/3, both terms decay at O(n^-2/3) [S1].
    convergence_rate = alpha_opt
    
    return {
        "alpha": alpha_opt,
        "beta_T": beta_T_opt,
        "convergence_rate": convergence_rate,
        "amse_order": f"O(n^{-convergence_rate})"
    }
```

### Parameters and Typical Values
*   $\alpha$: Kernel radius decay parameter. Optimal value: $2/3$ [S1].
*   $\beta_T$: Kernel bandwidth decay parameter. Optimal value: $1/2$ [S1].
*   $\mathcal{T}_1$: Initial kernel bandwidth. Not given in the sources.
*   $R_{b1}$: Initial kernel radius. Not given in the sources.

### Edge Cases and Pitfalls
*   **Asymptotic Limit**: The analysis is strictly asymptotic and describes behavior as $n \to \infty$ [S1]. Not given in the sources.
*   **Independence Assumption**: The variance decomposition (Eq. 36) assumes $\Psi$ and $\epsilon_j$ are independent [S1]. Not given in the sources.

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Strengths**: Provides a rigorous theoretical basis for parameter selection, ensuring optimal convergence rates ($O(n^{-2/3})$) for the radiance estimator [S1].
*   **Limitations**: The analysis is asymptotic and does not provide guidance for early iterations where the asymptotic behavior has not yet stabilized [S1]. It relies on the validity of the independence assumption between photon weights and error terms [S1].

## Background
The convergence analysis for Transient Progressive Photon Beams was presented in the paper "Progressive Transient Photon Beams" [S1]. The variance approximation technique follows the work of Kaplanyan and Dachsbacher (2013) [KD13], which was originally developed for Progressive Photon Mapping [KZ11] [S1]. The base method, Progressive Photon Beams, was introduced by Jarosz et al. (2011) [JNT*11] [S1]. This analysis extends those concepts to the transient (time-of-flight) domain [S1].

## Sources
[S1] Progressive Transient Photon Beams, https://doi.org/10.1111/cgf.13600, fetched 2026-10-27
