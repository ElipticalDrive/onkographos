# Error Estimate

Also called: Relative Error Metric

## Overview
Error Estimate calculates a relative error metric for adaptive stepping [S1, unofficial]. It normalizes a vector input against a threshold to produce a scalar error value for step control [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A vector $k$ (three floats), a vector $y$ (three floats), and a scalar `threshold` [S1, unofficial].
*   **Output:** A scalar relative error [S1, unofficial].

**Data Structures:**
*   $k$: Three-component vector [S1, unofficial].
*   $y$: Three-component vector [S1, unofficial].
*   `threshold`: Scalar float used to prevent division by zero [S1, unofficial].
*   `FLOAT_MIN`: The smallest positive normalized floating-point number for IEEE 754 single precision ($1.17549435 \times 10^{-38}$) [G].

**Steps:**
1. Compute the element-wise absolute values of $k$ and $y$ [S1, unofficial].
2. Find the maximum component of $|y|$ [S1, unofficial].
3. Compute the denominator as $\max(\max(|y|), \text{threshold})$ [S1, unofficial].
4. Compute the relative error vector $r_v$ by dividing $|k|$ by the denominator [S1, unofficial].
5. Return the maximum component of $r_v$ plus `FLOAT_MIN` [S1, unofficial].

**Formula:**
Let $k = [k_x, k_y, k_z]$ and $y = [y_x, y_y, y_z]$ be the input vectors.
$$
m_y = \max(|y_x|, |y_y|, |y_z|)
$$
$$
\text{denom} = \max(m_y, \text{threshold})
$$
$$
r_v = \left[ \frac{|k_x|}{\text{denom}}, \frac{|k_y|}{\text{denom}}, \frac{|k_z|}{\text{denom}} \right]
$$
$$
\text{error} = \max(r_v.x, \max(r_v.y, r_v.z)) + \text{FLOAT\_MIN}
$$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def error_estimate(k, y, threshold):
    """
    Calculates a relative error metric for adaptive stepping.
    
    Args:
        k (list/tuple of 3 floats): Input vector.
        y (list/tuple of 3 floats): Vector to normalize against.
        threshold (float): Minimum denominator to prevent division by zero.
        
    Returns:
        float: The computed relative error.
    """
    # Step 1: Element-wise absolute values
    abs_k = [abs(k[0]), abs(k[1]), abs(k[2])]
    abs_y = [abs(y[0]), abs(y[1]), abs(y[2])]
    
    # Step 2: Maximum component of |y|
    max_abs_y = max(abs_y)
    
    # Step 3: Denominator with threshold guard
    denom = max(max_abs_y, threshold)
    
    # Step 4: Relative error vector
    r_v = [abs_k[0] / denom, abs_k[1] / denom, abs_k[2] / denom]
    
    # Step 5: Maximum component plus FLOAT_MIN
    max_r_v = max(r_v[0], max(r_v[1], r_v[2]))
    return max_r_v + 1.17549435e-38  # FLOAT_MIN for IEEE 754 single precision [G]
```

**Edge Cases and Pitfalls:**
*   **Division by Zero:** The `threshold` parameter prevents division by zero when $y$ contains only zeros [S1, unofficial].
*   **Underflow:** Adding `FLOAT_MIN` ensures the result is strictly positive to avoid numerical underflow in subsequent comparisons [S1, unofficial].

## Subtopics

### [Data-Dependent Error Metric for Scalar Fields](6981-data-dependent-error-metric-for-scalar-fields.md)
Calculates refinement error for tetrahedral meshes based on proximity to an isovalue. It sets itself apart by restricting refinement to regions near a specific isovalue rather than summing squared differences over all points. Choose it when unnecessary computation in empty space must be avoided.

### [Stepsize Annealing](7542-stepsize-annealing.md)
Varies sampling density over training epochs for neural radiance fields. It sets itself apart by using a training-progress schedule rather than local field gradients or error metrics at inference. Choose it when balancing convergence speed and geometric accuracy during training.

### [Embedded Error Norm Calculation](13941-embedded-error-norm-calculation.md)
Computes a scalar error metric from a vector of local truncation errors and the current solution state. It sets itself apart by relying on numerical integration error rather than field derivatives [G]. Choose it when tolerance-based acceptance criteria are needed [G].

### [Adaptive Step Method](18199-adaptive-step-method.md)
Dynamically adjusts ray-marching step size to maintain a specified local truncation error. It sets itself apart by comparing Euler and Runge-Kutta 2 solutions to estimate error rather than using fixed distances or heuristic decay. Choose it when a user-friendly tolerance parameter is preferred over fixed distances.

## Operating characteristics
Not given in the sources.

## Background
The method originates from an implementation in the tink-expo/ntsl-graphics repository [S1, unofficial].

## Sources
[S1] tink-expo/ntsl-graphics, https://github.com/tink-expo/ntsl-graphics, fetched 2026-10-26 (unofficial)
