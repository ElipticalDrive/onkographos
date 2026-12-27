# Adam Optimizer

Also called: Adam (PyTorch implementation), Adaptive Moment Estimation, OurAdam, torch.optim.Adam

## Overview
The Adam optimizer is a stochastic optimization algorithm that computes adaptive learning rates for each parameter using estimates of the first and second moments of gradients [S1, unofficial]. It implements a functional API for computing parameter updates, supporting weight decay, the AMSGrad variant, and explicit rejection of sparse gradients [S1, unofficial]. It builds on the base [Custom Adam Implementation](9579-custom-adam-implementation.md) and differs from its sibling [Adam Optimizer with Torch Compatibility and Tile-Level Sparsity](13981-adam-optimizer-with-torch-compatibility-and-tile-level-spars.md) by handling dense gradients without tile-level sparsity optimizations [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A list of parameter groups, each containing parameters `p`, gradients `p.grad`, and hyperparameters (`lr`, `betas`, `eps`, `weight_decay`, `amsgrad`, `maximize`, `capturable`) [S1, unofficial].
*   **Outputs:** Updated parameters `p` in place [S1, unofficial].

**Data Structures:**
*   `state`: A dictionary mapping each parameter tensor `p` to its state [S1, unofficial].
    *   `step`: Scalar tracking the optimization step count [S1, unofficial].
    *   `exp_avg`: Tensor of same shape and device as `p`, storing the first moment estimate [S1, unofficial].
    *   `exp_avg_sq`: Tensor of same shape and device as `p`, storing the second moment estimate [S1, unofficial].
    *   `max_exp_avg_sq`: Tensor of same shape and device as `p`, storing the maximum second moment estimate (only if `amsgrad=True`) [S1, unofficial].

**Parameters:**
*   `lr` (learning rate): Default `1e-3` [S1, unofficial].
*   `betas`: Tuple of floats `(beta1, beta2)`, default `(0.9, 0.999)` [S1, unofficial].
*   `eps`: Term added to denominator for numerical stability, default `1e-8` [S1, unofficial].
*   `weight_decay`: L2 penalty coefficient, default `0` [S1, unofficial].
*   `amsgrad`: Boolean flag to enable the AMSGrad variant, default `False` [S1, unofficial].
*   `capturable`: Boolean flag for CUDA graph context, default `False` [S1, unofficial].

**Numbered Steps:**
1. Iterate over each parameter group `i` [S1, unofficial].
2. Extract `param`, `grad` (negated if `maximize=True`), `exp_avg`, `exp_avg_sq`, and `step_t` from the group and state [S1, unofficial].
3. Initialize state tensors if `len(state) == 0`: create `exp_avg`, `exp_avg_sq`, and optionally `max_exp_avg_sq` as tensors with the same shape and device as `param`, initialized to zero [S1, unofficial]. Set `step_t` to zero (or a CUDA tensor of zero if `capturable=True`) [S1, unofficial].
4. Increment the step counter: `step_t += 1` [S1, unofficial].
5. Apply weight decay to the gradient if `weight_decay != 0`: `grad = grad.add(param, alpha=weight_decay)` [S1, unofficial].
6. Update the first moment estimate: `exp_avg = beta1 * exp_avg + (1 - beta1) * grad` [S1, unofficial].
7. Update the second moment estimate: `exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad^2` [S1, unofficial].
8. Compute bias correction terms: `bias_correction1 = 1 - beta1^step_t` and `bias_correction2 = 1 - beta2^step_t` [S1, unofficial].
9. Compute the step size: `step_size = lr / bias_correction1` [S1, unofficial].
10. Compute the square root of the second bias correction: `bias_correction2_sqrt = sqrt(bias_correction2)` [S1, unofficial].
11. Compute the denominator for the parameter update: if `amsgrad`, update `max_exp_avg_sq = max(max_exp_avg_sq, exp_avg_sq / bias_correction2)` and set `denom = sqrt(max_exp_avg_sq) / bias_correction2_sqrt + eps`; otherwise, set `denom = sqrt(exp_avg_sq) / bias_correction2_sqrt + eps` [S1, unofficial].
12. Update the parameter using the addcdiv operation: `param = param - step_size * (exp_avg / denom)` [S1, unofficial].
13. Store the updated moment estimates and parameter back into the state lists if using the non-capturable path with relevant indexing [S1, unofficial].

**Formulas:**
$$ m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t $$
$$ v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 $$
$$ \widehat{m_t} = \frac{m_t}{1 - \beta_1^t} $$
$$ \widehat{v_t} = \frac{v_t}{1 - \beta_2^t} $$
If `amsgrad` is true:
$$ \widehat{v_t}^{max} = \max(\widehat{v_t}^{max}, \widehat{v_t}) $$
$$ \theta_t = \theta_{t-1} - \gamma \frac{\widehat{m_t}}{\sqrt{\widehat{v_t}^{max}} + \epsilon} $$
If `amsgrad` is false:
$$ \theta_t = \theta_{t-1} - \gamma \frac{\widehat{m_t}}{\sqrt{\widehat{v_t}} + \epsilon} $$
Where $\gamma = \frac{lr}{1 - \beta_1^t}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adam_step(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, lr, beta1, beta2, eps, weight_decay, amsgrad, maximize, capturable):
    for i in range(len(params)):
        param = params[i]
        grad = grads[i]
        exp_avg = exp_avgs[i]
        exp_avg_sq = exp_avg_sqs[i]
        step_t = state_steps[i]

        # Lazy initialization
        if step_t == 0:
            exp_avgs[i] = [0.0] * len(param)
            exp_avg_sqs[i] = [0.0] * len(param)
            if amsgrad:
                max_exp_avg_sqs[i] = [0.0] * len(param)
            state_steps[i] = 0
            exp_avg = exp_avgs[i]
            exp_avg_sq = exp_avg_sqs[i]
            if amsgrad:
                max_exp_avg_sq = max_exp_avg_sqs[i]

        # Increment step
        state_steps[i] += 1
        step_t = state_steps[i]

        # Weight decay
        if weight_decay != 0:
            grad = [g + weight_decay * p for g, p in zip(grad, param)]

        # Update first moment estimate
        exp_avgs[i] = [beta1 * e + (1.0 - beta1) * g for e, g in zip(exp_avg, grad)]
        exp_avg = exp_avgs[i]

        # Update second moment estimate
        exp_avg_sqs[i] = [beta2 * v + (1.0 - beta2) * (g ** 2) for v, g in zip(exp_avg_sq, grad)]
        exp_avg_sq = exp_avg_sqs[i]

        # Bias correction terms
        bias_correction1 = 1.0 - beta1 ** step_t
        bias_correction2 = 1.0 - beta2 ** step_t

        # Compute step size
        step_size = lr / bias_correction1

        # Compute square root of second bias correction
        bias_correction2_sqrt = bias_correction2 ** 0.5

        # Compute denominator
        if amsgrad:
            max_exp_avg_sq = max_exp_avg_sqs[i]
            max_exp_avg_sqs[i] = [max(m, v / bias_correction2) for m, v in zip(max_exp_avg_sq, exp_avg_sq)]
            max_exp_avg_sq = max_exp_avg_sqs[i]
            denom = [(m ** 0.5 / bias_correction2_sqrt) + eps for m in max_exp_avg_sq]
        else:
            denom = [(v ** 0.5 / bias_correction2_sqrt) + eps for v in exp_avg_sq]

        # Update parameter
        if maximize:
            params[i] = [p + step_size * (e / d) for p, e, d in zip(param, exp_avg, denom)]
        else:
            params[i] = [p - step_size * (e / d) for p, e, d in zip(param, exp_avg, denom)]
```

**Edge Cases and Pitfalls:**
*   **Sparse Gradients:** Sparse gradients are not supported; a `RuntimeError` is raised if `p.grad.is_sparse` is true [S1, unofficial].
*   **CUDA Graph Capturing:** If `capturable=True`, `params` and `state_steps` must be CUDA tensors [S1, unofficial]. Direct computation of `1 - beta^step` is not permitted in some CUDA graph contexts; `torch.pow` and arithmetic operations are used instead [S1, unofficial].
*   **Precision:** The `eps` term prevents division by zero and stabilizes training when gradients are small [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1, unofficial]
*   **Memory Complexity:** Not given in the sources. [S1, unofficial]
*   **Measured Performance:** Not given in the sources. [S1, unofficial]
*   **Strengths:** Not given in the sources. [S1, unofficial]
*   **Limitations:** Sparse gradients are not supported [S1, unofficial].
*   **When to Use:** Not given in the sources. [S1, unofficial]
*   **When Not to Use:** Not given in the sources. [S1, unofficial]

## Background
The implementation described here is based on the PyTorch `torch.optim.Adam` API, adapted for use in the Hierarchical 3D Gaussians framework [S1, unofficial].

## Sources
[S1] graphdeco-inria/hierarchical-3d-gaussians, https://github.com/graphdeco-inria/hierarchical-3d-gaussians, fetched 2026-11-03 (unofficial)
