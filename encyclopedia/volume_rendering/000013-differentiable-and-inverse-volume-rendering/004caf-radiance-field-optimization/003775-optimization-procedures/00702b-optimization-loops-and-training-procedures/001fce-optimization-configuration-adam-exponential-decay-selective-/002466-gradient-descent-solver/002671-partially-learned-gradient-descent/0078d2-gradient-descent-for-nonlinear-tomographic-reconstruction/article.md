# Gradient Descent for Nonlinear Tomographic Reconstruction

Also called: GD for Nonconvex CT, Nonlinear CT Reconstruction via GD

## Overview
This method solves the nonlinear tomographic reconstruction problem by minimizing a nonconvex loss function using gradient descent, proving that geometric convergence is achievable with far fewer measurements than the signal dimension $n$ [S1]. It distinguishes itself from linearized approaches by handling nonlinear forward models directly, which significantly reduces artifacts in challenging scenarios such as metal dental crowns and low-dose X-rays [S1]. Unlike its sibling [Partially Learned Gradient Descent](3771-partially-learned-gradient-descent.md), this method relies purely on physics-based gradient steps without learnable neural network updates or regularization terms [S1, 3771-partially-learned-gradient-descent.md].

## How it works

### Inputs and Outputs
- **Inputs**:
  - $A \in \mathbb{R}^{m \times n}$: Measurement matrix where rows $a_i^\top$ are measurement vectors [S1].
  - $y \in \mathbb{R}^m$: Observed measurements [S1].
  - $x \in \mathbb{R}^n$: The unknown signal (ground truth for analysis) [S1].
  - $m$: Number of measurements [S1].
  - $\mu_t$: Step sizes [S1].
- **Outputs**:
  - $z_T$: The reconstructed estimate after $T$ iterations [S1].

### Data Structures
- **Signal Estimate**: $z_t \in \mathbb{R}^n$, a dense vector of size $n$ [S1].
- **Gradient**: $\nabla L(z_t) \in \mathbb{R}^n$, computed from the loss function [S1].
- **Projection Operator**: $P_K(\cdot)$, projecting onto a constraint set $K$ (e.g., bounded support or non-negativity) [S1]. If unconstrained, $P_K$ is the identity [S1].

### Formulas and Definitions
The loss function $L(z)$ corresponds to the nonlinear forward model [S1]. The gradient is defined as:
$$ \nabla L(z) = \frac{1}{m} \sum_{i=1}^m \left( 1_{\{a_i^\top z \ge 0\}} e^{-(a_i^\top z)_+} - y_i \right) a_i $$
Key constants for convergence analysis:
- **Local Pseudoconvexity Constant ($\alpha$)**: Satisfies $\langle \nabla L(z), z - x \rangle \ge \alpha \|z - x\|_{\ell_2}^2$ for all $z$ in the local neighborhood $N(x)$ [S1].
  - $\alpha$ is determined by the lower bound on expected correlation [S1].
  - Case 2 (negative correlation region $\frac{x^\top h}{\|x\|_{\ell_2} \|h\|_{\ell_2}} < -0.6$) provides a tighter bound than Case 1 [S1].
  - For $r = \frac{1}{4}\|x\|_{\ell_2}$ and $\rho = -0.6$, the bound involves terms like $e^{-(5\|x\|_{\ell_2} + 2)}$ [S1].
- **Local Smoothness Constant ($L$)**: $L = 8(1 + \sqrt{n/m})$ [S1].
  - Bounds the gradient norm: $\|\nabla L(z)\|_{\ell_2} \le L \|z - x\|_{\ell_2}$ [S1].
- **Measurement Requirements**:
  - Initialization: $m \ge c_1 e^{c_2 \|x\|_{\ell_2}^2} m_0$ [S1].
  - Local Convergence: $m \ge c(n + \sqrt{n})$ [S1].

### Parameters
- **Step Size ($\mu_t$)**:
  - $\mu_1$: Chosen to ensure $z_1$ falls within the local neighborhood $N(x)$ [S1]. In expectation, this recovers $x$ exactly if chosen appropriately [S1].
  - $\mu_{t+1}$ for $t > 1$: Must be in the interval $(0, 2B]$ to ensure geometric convergence, where $B$ is related to the pseudoconvexity constant $\alpha$ [S1].
- **Local Neighborhood ($N(x)$)**: Defined as $\{z \in \mathbb{R}^n : \|z - x\|_{\ell_2} \le \frac{1}{4}\|x\|_{\ell_2}\}$ [S1].

### Numbered Steps
1. **Initialization**: Set $z_0 = 0$ [S1].
2. **First Iteration**: Compute the gradient $\nabla L(z_0)$ and update:
   $$ z_1 = P_K(z_0 - \mu_1 \nabla L(z_0)) $$
   Ensure $\mu_1$ is chosen such that $\|z_1 - x\|_{\ell_2} \le \frac{1}{4}\|x\|_{\ell_2}$ with high probability [S1].
3. **Subsequent Iterations**: For $t = 1, 2, \dots, T-1$:
   a. Compute the gradient $\nabla L(z_t)$ [S1].
   b. Update the estimate:
      $$ z_{t+1} = P_K(z_t - \mu_{t+1} \nabla L(z_t)) $$
   c. Ensure $\mu_{t+1} \in (0, 2B]$ [S1].
4. **Output**: Return $z_T$ [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def gradient_descent_nonlinear_ct(A, y, m, n, mu_1, mu_t, T, P_K):
    """
    Gradient Descent for Nonlinear Tomographic Reconstruction.
    
    Args:
        A: Measurement matrix of shape (m, n).
        y: Measurement vector of shape (m,).
        m: Number of measurements.
        n: Dimension of the signal.
        mu_1: Step size for the first iteration.
        mu_t: Step size for subsequent iterations (must be in (0, 2B]).
        T: Total number of iterations.
        P_K: Projection operator onto constraint set K. If unconstrained, identity.
        
    Returns:
        z_T: Reconstructed signal estimate.
    """
    # Initialize z_0 to zero vector
    z = [0.0] * n
    
    # Iterations 1 to T
    for t in range(T):
        # Compute gradient at current estimate
        grad = compute_gradient(A, y, z, m, n)
        
        # Select step size: mu_1 for first iteration, mu_t for subsequent
        step = mu_1 if t == 0 else mu_t
        
        # Update estimate
        z_new = [z[i] - step * grad[i] for i in range(n)]
        z = P_K(z_new)
        
    return z

def compute_gradient(A, y, z, m, n):
    """
    Computes the gradient of the nonlinear loss function.
    L(z) = (1/m) * sum( (1_{a_i^T z >= 0} * exp(-(a_i^T z)_+) - y_i)^2 )
    Gradient: (1/m) * sum( (1_{a_i^T z >= 0} * exp(-(a_i^T z)_+) - y_i) * a_i )
    """
    grad = [0.0] * n
    for i in range(m):
        # Extract row a_i
        a_i = A[i]
        
        # Compute a_i^T z
        az = sum(a_i[j] * z[j] for j in range(n))
        
        # Compute ReLU-like term: (a_i^T z)_+
        az_pos = max(0.0, az)
        
        # Compute exponential term: exp(-(a_i^T z)_+)
        exp_term = math.exp(-az_pos)
        
        # Indicator: 1 if a_i^T z >= 0, else 0
        indicator = 1.0 if az >= 0.0 else 0.0
        
        # Loss residual for this measurement
        residual = indicator * exp_term - y[i]
        
        # Add to gradient
        for j in range(n):
            grad[j] += residual * a_i[j]
            
    # Average over m measurements
    for j in range(n):
        grad[j] /= m
            
    return grad
```

### Edge Cases and Pitfalls
- **Initialization Failure**: The convergence guarantee only holds if $z_1$ falls within the local neighborhood $N(x)$ [S1]. If $\mu_1$ is not chosen appropriately, the algorithm may diverge [S1].
- **Negative Correlation Region**: In the region where the correlation between $x$ and $h$ is negative ($\frac{x^\top h}{\|x\|_{\ell_2} \|h\|_{\ell_2}} < -0.6$), the lower bound on correlation is determined by Case 2 analysis, which provides a tighter bound than Case 1 [S1]. Using the Case 1 bound may lead to overly conservative step sizes [S1].
- **Measurement Count**: If $m$ is too small (specifically, if $m < c(n + \sqrt{n})$), local convergence is not guaranteed [S1].

## Subtopics

### Noisy Gradient Descent for Tomographic Reconstruction
Gradient descent applied to a measurement model corrupted by additive noise $\epsilon_i$, with convergence bounded to a noise floor proportional to the noise magnitude [S1]. The measurement model is $y_i = f(a_i^\top x) + \epsilon_i$ [S1]. The first iterate is $\tilde{z}_1 = -\mu_1 \nabla \tilde{L}(z=0) = \frac{\mu_1}{2m} \sum_{i=1}^m a_i (f(a_i^\top x) + \epsilon_i)$ [S1]. Subsequent iterates follow $\tilde{z}_{t+1} = \tilde{z}_t - \mu_{t+1} \nabla \tilde{L}(\tilde{z}_t)$ [S1]. The step size $\mu_{t+1}$ must satisfy $\mu_{t+1} \in (0, 2B]$ to make the gradient norm term negative in the recursion [S1]. The squared error satisfies $\|\tilde{z}_{t+1} - x\|_{\ell_2}^2 \le (1 - \mu_{t+1} A) \|\tilde{z}_t - x\|_{\ell_2}^2 + \mu_{t+1} (\Delta^2 / A)$ [S1]. Convergence stalls at a noise floor bounded by $\Delta/A$ [S1]. The initial noisy iterate $\tilde{z}_1$ must still land within the local neighborhood $N(x)$ for the theoretical bounds to apply [S1].

## Operating characteristics

### Time and Memory Complexity
Not given in the sources.

### Measured Performance
Tested on 3D cone-beam CT reconstruction with synthetic Shepp-Logan phantoms and real human skulls with metal dental crowns [S1]. Nonlinear reconstruction reduces metal artifacts compared to standard linearized reconstruction [S1].

### Scaling
Geometric convergence rate of $1 - 2\mu\alpha$ per iteration, provided step size $\mu < 2B$ [S1]. Requires $m \ge c(n + \sqrt{n})$ for local convergence, suggesting linear scaling with $n$ in terms of measurement requirements [S1].

### Strengths and Limitations
- **Strengths**: Provable geometric convergence with fewer measurements than $n$; handles nonlinear forward models; reduces metal artifacts [S1].
- **Limitations**: Requires careful initialization ($\mu_1$); sensitive to the choice of step size $\mu_t$; convergence guarantees are local [S1].

### When to Use
- Use for nonlinear tomographic reconstruction, especially in the presence of metal components or low-dose X-rays where linear methods fail [S1].
- Do not use if the number of measurements is insufficient to satisfy the local convergence condition $m \ge c(n + \sqrt{n})$ [S1].

## Background

### Origin
The method was introduced in the paper "Gradient Descent Provably Solves Nonlinear Tomographic Reconstruction" [S1].

### History and Development
The work builds on theoretical results for nonconvex optimization, specifically pseudoconvexity and smoothness, applied to the nonlinear CT reconstruction problem [S1]. It demonstrates that gradient descent can solve the problem with far fewer measurements than the signal dimension, paralleling results from linear reconstruction but for a nonlinear forward model [S1].

### Usage
Used in 3D cone-beam CT reconstruction, specifically for scenarios with metal dental crowns and synthetic Shepp-Logan phantoms [S1].

## Sources

[S1] Gradient Descent Provably Solves Nonlinear Tomographic Reconstruction., https://doi.org/10.1109/tit.2026.3677729, fetched 2026-10-27
