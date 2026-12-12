# Discrete Volume Transmittance Integration > Discrete Radiance Step Integration

Also called: CPU Volume Transport (Single Ray), Discrete RTE Step, Discrete Radiance Step Integration, Small Step Radiance Update, Transport Step, Transport Step Function

## Overview
Discrete Radiance Step Integration computes the outgoing radiance after a single sample step of length $ds$ through a participating medium, given the incoming radiance, extinction coefficient, and emission source term [S1, unofficial]. It serves as the fundamental kernel for accumulating radiance along a ray, building on the transmittance computed by [Discrete Volume Transmittance Integration](3905-discrete-volume-transmittance-integration.md) [G]. Unlike [Heterogeneous Medium Transmittance](4909-heterogeneous-medium-transmittance.md) which focuses solely on energy loss, or [Analytic Transmittance Integration](5116-analytic-transmittance-integration.md) which assumes constant coefficients over the step, this method explicitly handles the coupled update of radiance and accounts for the source term's contribution, using a numerically stable approximation for small optical depths [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   $I$: Incoming radiance (scalar or vector, typically float).
    *   $\sigma$: Extinction coefficient (float).
    *   $q$: Emission source term (float).
    *   $ds$: Step size along the ray (float).
*   **Output:**
    *   $I_{out}$: Outgoing radiance after the step.

**Data Structures:**
No complex data structures are required; the operation is a scalar function applied per sample [S1, unofficial].

**Steps:**
1.  Calculate the optical depth $\tau$ for the step:
    $$ \tau = \sigma \cdot ds $$
2.  Check for small optical depth to avoid precision loss and division by zero:
    *   If $|\tau| < 10^{-5}$, use the linear approximation:
        $$ I_{out} = I + q \cdot ds - I \cdot \tau $$
    *   Otherwise, calculate the transmittance loss factor $T_{loss}$:
        $$ T_{loss} = 1 - e^{-\tau} $$
        This is computed numerically as $T_{loss} = -\text{expm1}(-\tau)$ for stability [S1, unofficial].
3.  Compute the outgoing radiance using the loss factor:
    $$ I_{out} = I \cdot (1 - T_{loss}) + \frac{q}{\sigma} \cdot T_{loss} $$
    Substituting $T_{loss} = 1 - e^{-\tau}$ recovers the standard analytical solution $I_{out} = I \cdot e^{-\tau} + \frac{q}{\sigma} \cdot (1 - e^{-\tau})$ [S1, unofficial].

**Parameters:**
*   $ds$: Step size. Typical value in benchmarks is $0.01$ [S1, unofficial].
*   Threshold: $10^{-5}$ for the small optical depth check [S1, unofficial].

**Pitfalls:**
*   **Precision:** Direct exponentiation for very small $\tau$ loses precision; the linear approximation branch handles this [S1, unofficial].
*   **Division by Zero:** The non-small $\tau$ branch divides by $\sigma$. If $\sigma = 0$, then $\tau = 0$, which triggers the small $\tau$ branch and avoids division by zero [S1, unofficial]. However, if $\sigma$ is extremely small but non-zero such that $\tau \ge 10^{-5}$, division by a tiny $\sigma$ can cause overflow [S1, unofficial].
*   **Variable Naming:** The source code variable `one_minus_T` represents the transmittance *loss* ($1 - T$), not transmittance itself [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def transport_step(I: float, sigma: float, q: float, ds: float) -> float:
    """
    Computes the outgoing radiance after a single step through a participating medium.
    
    Args:
        I: Incoming radiance.
        sigma: Extinction coefficient.
        q: Emission source term.
        ds: Step size.
        
    Returns:
        Outgoing radiance.
    """
    tau = sigma * ds
    
    # Small optical depth approximation to avoid precision loss and division by zero
    if abs(tau) < 1e-5:
        return I + q * ds - I * tau
    else:
        # Calculate T_loss = 1 - exp(-tau)
        # Using expm1 for numerical stability: expm1(x) = exp(x) - 1
        # T_loss = 1 - exp(-tau) = -(exp(-tau) - 1) = -expm1(-tau)
        T_loss = -math.expm1(-tau)
        
        # Standard solution: I_out = I * exp(-tau) + (q/sigma) * (1 - exp(-tau))
        # Since T_loss = 1 - exp(-tau), then exp(-tau) = 1 - T_loss
        # I_out = I * (1 - T_loss) + (q / sigma) * T_loss
        return I * (1.0 - T_loss) + (q / sigma) * T_loss

def integrate_radiance(I0: float, sigma_samples: list, source_samples: list, ds: float) -> float:
    """
    Iteratively applies the transport step along a ray.
    
    Args:
        I0: Initial incoming radiance.
        sigma_samples: List of extinction coefficients for each sample.
        source_samples: List of emission source terms for each sample.
        ds: Step size (assumed constant for all samples).
        
    Returns:
        Final accumulated radiance.
    """
    I = I0
    num_samples = len(sigma_samples)
    
    for i in range(num_samples):
        I = transport_step(I, sigma_samples[i], source_samples[i], ds)
        
    return I
```

## Subtopics

### [Ray Integration](18634-ray-integration.md)
Provides the continuous mathematical formulation of radiance accumulation, serving as the theoretical basis for this discrete approximation. Choose this when you need the analytical derivation rather than the discrete implementation.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per sample step; $O(N)$ per ray for $N$ samples [G].
*   **Memory Complexity:** $O(1)$ auxiliary space [G].
*   **Performance:** The `expm1` logic ensures numerical stability for dense media, while the linear approximation avoids expensive exponentiation for small $\tau$ [S1, unofficial].
*   **Strengths:** Numerically stable for small steps; correctly handles the source term; simple implementation [S1, unofficial].
*   **Limitations:** Assumes constant $\sigma$ and $q$ over $ds$; accuracy degrades if medium properties vary significantly within a step [S1, unofficial].
*   **When to use:** CPU-based volume rendering or simple GPU kernels requiring step-wise integration [G].
*   **When not to use:** Highly heterogeneous media requiring larger steps for performance; consider adaptive stepping or higher-order methods [G].

## Background
The method originates from discrete approximations of the Radiative Transfer Equation (RTE) [G]. The specific implementation details, including the small optical depth threshold and `expm1` logic, are derived from the `hpc_foundational_demos` repository [S1, unofficial]. It is a standard technique in CPU volume rendering and serves as a building block for more complex light transport algorithms [G].

## Sources
[S1] wyh1309/hpc_foundational_demos, https://github.com/wyh1309/hpc_foundational_demos, fetched 2026-10-26 (unofficial)
