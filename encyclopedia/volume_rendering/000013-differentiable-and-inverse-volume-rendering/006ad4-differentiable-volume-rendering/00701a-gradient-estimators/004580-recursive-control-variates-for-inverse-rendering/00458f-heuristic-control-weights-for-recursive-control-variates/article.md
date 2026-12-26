# Heuristic Control Weights for Recursive Control Variates

Also called: Fixed alpha, Heuristic Control Weights, Steady-state alpha, alpha_n heuristics

## Overview
Heuristic Control Weights are simplified strategies for setting the control weight $\alpha_n$ in Recursive Control Variates for Inverse Rendering [11549-recursive-control-variates-for-inverse-rendering.md] without computing dynamic statistics [S1]. They serve as baseline heuristics to understand the failure modes of naive weight selection, contrasting with the adaptive weight update in [Recursive Control Variate Gradient Estimator](22686-recursive-control-variate-gradient-estimator.md) [S1, S2].

## How it works
**Inputs and Outputs:**
- Input: Iteration index $n$, constant parameter $\eta$.
- Output: Control weight $\alpha_n$.

**Data Structures:**
- None required for the weight calculation itself [G].

**Steps:**
1. Select a heuristic formula based on the desired behavior:
   - **Fixed Alpha:** Set $\alpha_n = 1$ for all $n$ [S1].
   - **Steady-State Alpha:** Set $\alpha_n = \frac{\eta}{n+1}$, where $\eta$ is a constant and $n$ is the iteration index [S1].

**Formulas:**
- Fixed: $\alpha_n = 1$ [S1].
- Steady-State: $\alpha_n = \frac{\eta}{n+1}$ [S1].

**Parameters:**
- $\eta$: A constant scaling factor [S1].

**Pitfalls:**
- Setting $\alpha_n = 1$ causes unbounded variance because the previous control variate is never down-weighted while independent random variation continues to be added per Equation (6) of the parent method [S1, S2].
- Setting $\alpha_n = \frac{\eta}{n+1}$ results in a uniform combination over all prior control variates regardless of how similar each one is to the current scene [S1]. (Source [S2] describes an equivalent form $\frac{n}{n+1}$ with the same failure mode [S2]).
- The optimal value of $\alpha_n$ strongly depends on the optimization trajectory, which these heuristics ignore [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def heuristic_control_weight_fixed(n):
    """Returns alpha_n = 1."""
    return 1.0

def heuristic_control_weight_steady_state(n, eta):
    """Returns alpha_n = eta / (n + 1).
    
    Args:
        n: Current iteration index.
        eta: Constant scaling factor.
    """
    return eta / (n + 1)
```

## Subtopics

### Bias Mitigation in Control Variate Weight Update
This variant addresses the bias introduced by correlating the control weight $\alpha_n$ with the current estimate [S2]. If running (co-)variance statistics are updated before evaluating the control variate estimate $\langle F^n \rangle_{CV}$, $\alpha_n$ becomes correlated with the current image, adding significant bias [S2]. To mitigate this, the statistics are updated *after* evaluating $\langle F^n \rangle_{CV}$ [S2]. This ensures that $\alpha_n$ and $\langle F^{n-1} \rangle_{n-1}$ are statistically independent [S2]. While this removes the correlation with the immediate previous rendering, small bias remains because $\alpha_n$ is still correlated with $\langle F^{n-1} \rangle_{CV}$, which is computed using a stream of previous renderings [S2]. This trade-off reduces bias in the loss function gradient at the cost of a small amount of bias in the control variate itself [S2].

## Operating characteristics
- **Time and Memory Complexity:** Not given in the sources.
- **Strengths:** Simple to implement and requires no covariance statistics computation [S1].
- **Limitations:** Fixed alpha leads to unbounded variance. Steady-state alpha leads to uniform weighting of all history, ignoring scene similarity. Both are suboptimal compared to adaptive methods [S1, S2].
- **When to use:** Only for baseline comparison or when computational resources for statistics are unavailable [G]. Not recommended for production differentiable rendering due to variance and bias issues [S1, S2].

## Background
The heuristics were proposed as intuitive alternatives to statistically derived weights in Recursive Control Variates for Inverse Rendering [S1]. They were motivated by the observation that large $\alpha_n$ values correlate with low variance and accurate reconstruction [S1]. Analysis revealed their failure modes, and the observation that the optimal $\alpha_n$ strongly depends on the optimization trajectory motivated the adaptive weight definition in the parent method [S1].

## Sources
[S1] Recursive Control Variates for Inverse Rendering, https://doi.org/10.1145/3592139, fetched 2026-10-27
[S2] Recursive Control Variates for Inverse Rendering, https://research.nvidia.com/labs/rtr/publication/nicolet2023recursive/, fetched 2026-11-08
