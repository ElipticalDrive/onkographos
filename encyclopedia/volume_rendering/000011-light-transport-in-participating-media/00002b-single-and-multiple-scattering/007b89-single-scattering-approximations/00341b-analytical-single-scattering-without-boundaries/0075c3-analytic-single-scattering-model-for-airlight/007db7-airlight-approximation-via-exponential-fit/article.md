# Airlight Approximation via Exponential Fit

Also called: Exponential Fit Airlight Approximation

## Overview
This method approximates the ratio of integrals representing airlight scattering as an exponential function of the extinction coefficient $\kappa$ and the integration limit angle $\theta_1$ [S1, unofficial]. It distinguishes itself from sibling methods by fitting an exponential function to the integral ratio using a precomputed constant matrix, enabling per-pixel re-evaluation at interactive rates without precomputation [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   $\theta_1$: The integration limit angle [S1, unofficial].
    *   $\kappa$: The extinction coefficient [S1, unofficial].
*   **Outputs:**
    *   The approximated ratio of the forward scattering integral to the backward scattering integral [S1, unofficial].

**Data Structures:**
*   **Constant Matrix ($M$):** A $3 \times 4$ matrix of floating-point coefficients [S1, unofficial].
    *   Row 1: $[-0.096, 0.106, 0.5774, 0.0587]$ [S1, unofficial].
    *   Row 2: $[-0.1299, 0.4204, 0.3811, 0.0593]$ [S1, unofficial].
    *   Row 3: $[0.0171, -0.1586, -0.0424, 1.0879]$ [S1, unofficial].
*   **Power Vector ($P$):** A $4 \times 1$ vector containing descending powers of $\theta_1^{-1}$ [S1, unofficial].
    *   $P = [\theta_1^{-1}, \theta_1^{-2}, \theta_1^{-3}, \theta_1^{-4}]^T$ [S1, unofficial].

**Numbered Steps:**
1. Compute the power vector $P$ from the input angle $\theta_1$ [S1, unofficial].
2. Multiply the constant matrix $M$ by the power vector $P$ to obtain the coefficient vector $C = [f(\theta_1), g(\theta_1), h(\theta_1)]^T$ [S1, unofficial].
3. Extract $f(\theta_1)$ and $g(\theta_1)$ from the resulting vector [S1, unofficial].
4. Compute the approximation using the formula $f(\theta_1) e^{-g(\theta_1) \kappa^{1/2}}$ [S1, unofficial].

**Formula:**
The ratio of the forward scattering integral (numerator) to the backward scattering integral (denominator) is approximated by [S1, unofficial]:

$$ \frac{\int_0^{\theta_1} e^{-\kappa(\sec \theta + \tan \theta)} d\theta}{\int_0^{\frac{\pi}{2}} e^{-\kappa(\sec \theta - \tan \theta)} d\theta} \approx f(\theta_1) e^{-g(\theta_1) \kappa^{1/2}} $$

Where:
*   $\theta_1$ is the integration limit angle [S1, unofficial].
*   $\kappa$ is the extinction coefficient [S1, unofficial].
*   $f(\theta_1)$ and $g(\theta_1)$ are coefficient functions derived from the matrix multiplication [S1, unofficial].

The coefficients are computed as [S1, unofficial]:

$$ \begin{bmatrix} f(\theta_1) \\ g(\theta_1) \\ h(\theta_1) \end{bmatrix} = \begin{bmatrix} -0.096 & 0.106 & 0.5774 & 0.0587 \\ -0.1299 & 0.4204 & 0.3811 & 0.0593 \\ 0.0171 & -0.1586 & -0.0424 & 1.0879 \end{bmatrix} \begin{bmatrix} \theta_1^{-1} \\ \theta_1^{-2} \\ \theta_1^{-3} \\ \theta_1^{-4} \end{bmatrix} $$

**Parameters:**
*   Typical values for the Henyey-Greenstein phase function asymmetry parameter $g$ tested include $0.7$ and $0.4$ [S1, unofficial].
*   Typical scattering/extinction coefficient values $\beta$ tested include $0.01$, $0.04$, and $0.05$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Backward Scattering Error:** Achieving quantitatively small fractional error for backward scattering with the Henyey-Greenstein phase function remains an open problem [S1, unofficial]. However, because the magnitude of the backward scattering component is usually smaller, large fractional errors in this component do not produce noticeable differences in the final image [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def airlight_exponential_fit(theta1, kappa):
    """
    Approximates the ratio of forward to backward scattering integrals.
    
    Args:
        theta1 (float): Integration limit angle in radians.
        kappa (float): Extinction coefficient.
        
    Returns:
        float: Approximated ratio value.
    """
    import math
    
    # Constant matrix M (3x4)
    M = [
        [-0.096, 0.106, 0.5774, 0.0587],
        [-0.1299, 0.4204, 0.3811, 0.0593],
        [0.0171, -0.1586, -0.0424, 1.0879]
    ]
    
    # Compute power vector P (4x1)
    inv_theta = 1.0 / theta1
    P = [inv_theta, inv_theta**2, inv_theta**3, inv_theta**4]
    
    # Matrix-vector multiplication to get coefficients f and g
    f = sum(M[0][i] * P[i] for i in range(4))
    g = sum(M[1][i] * P[i] for i in range(4))
    
    # Compute approximation: f * exp(-g * sqrt(kappa))
    result = f * math.exp(-g * math.sqrt(kappa))
    
    return result
```

## Operating characteristics
*   **Time Complexity:** $O(1)$ per pixel, requiring a fixed number of arithmetic operations including matrix-vector multiplication and exponential evaluation [G].
*   **Memory Complexity:** $O(1)$, requiring only storage for the constant matrix and intermediate variables [G].
*   **Measured Performance:** On an Intel Centrino laptop with 4GB RAM and nVIDIA GT-240M GPU, rendering at 512x512 resolution achieves more than 90 frames per second [S1, unofficial]. Compared to a povRay Monte Carlo implementation which takes 10 seconds to render the same scene, the pixel shader implementation renders it more than a thousand times a second [S1, unofficial].
*   **Strengths:** Real-time performance, no precomputation required, and straightforward implementation in pixel shaders [S1, unofficial].
*   **Limitations:** Approximation error in backward scattering, though visually negligible due to its lower magnitude [S1, unofficial].
*   **When to use:** Real-time applications requiring efficient single scattering approximation [S1, unofficial].
*   **When not to use:** Applications requiring high-accuracy backward scattering or where precomputation is feasible and acceptable [S1, unofficial].

## Background
The method addresses the need for efficient single scattering approximation in real-time graphics, building on the Analytic Single Scattering Model for Airlight [S1, unofficial]. The approach was implemented in a pixel shader to demonstrate its efficiency compared to Monte Carlo methods [S1, unofficial].

## Sources
[S1] SCITEPRESS - SCIENCE AND TECHNOLOGY PUBLICATIONS, https://www.scitepress.org/PublishedPapers/2011/33739/, fetched 2026-12-26 (unofficial)
