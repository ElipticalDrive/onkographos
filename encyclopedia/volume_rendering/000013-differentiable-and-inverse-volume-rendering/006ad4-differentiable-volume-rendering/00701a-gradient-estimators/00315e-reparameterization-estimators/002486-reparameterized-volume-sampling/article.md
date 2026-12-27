# Reparameterized Volume Sampling

Also called: Differentiable Volume Sampling, Inverse CDF Sampling

## Overview
Reparameterized Volume Sampling is a differentiable volume rendering technique that computes color estimates by sampling points on a ray using the inverse of the cumulative density function (CDF), allowing gradients to back-propagate through the sampling locations with respect to the density field [S1, unofficial]. Unlike NeRF's hierarchical sampling which uses an auxiliary coarse model trained separately, this method learns sampling points end-to-end without auxiliary networks [S1, unofficial]. Compared to standard importance sampling with uniform distribution, this stratified reparameterized sampling exhibits lower variance [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A ray $\mathbf{r}$ defined by origin $t_{r_1}$ and far plane $t_f$, a density field $\sigma_{\mathbf{r}}(t)$, and a radiance field $c_{\mathbf{r}}(t)$ [S1, unofficial].
- Output: A differentiable color estimate $C(\mathbf{r})$ [S1, unofficial].

**Data Structures:**
- **Knots:** A set of $m$ points $t_0, t_1, \dots, t_m$ along the ray. Typically, a uniform grid with $m=256$ knots is slightly perturbed [S1, unofficial].
- **Density Approximation:** The density $\sigma_{\mathbf{r}}(t)$ is approximated as a piecewise linear function between knots [S1, unofficial]. For $t \in [t_i, t_{i+1}]$:
  $$ \sigma_{\mathbf{r}}(t) = \sigma_{\mathbf{r}}(t_i) \frac{t_{i+1}-t}{t_{i+1}-t_i} + \sigma_{\mathbf{r}}(t_{i+1}) \frac{t-t_i}{t_{i+1}-t_i} $$
  [S1, unofficial]

**Steps:**
1. **Approximate Density and CDF:** Compute the piecewise linear density approximation over the $m$ knots, which yields a piecewise quadratic cumulative distribution function (CDF) $F_{\mathbf{r}}(t)$ [S1, unofficial]. The CDF is defined as:
   $$ F_{\mathbf{r}}(t) = 1 - \exp\left(-\int_{t_{r_1}}^t \sigma_{\mathbf{r}}(s) ds\right) $$
   [S1, unofficial]
2. **Generate Stratified Samples:** Draw $k$ stratified random samples $u_j \in [0, 1]$ for $j=1,\dots,k$ [S1, unofficial]. Compute the target cumulative opacity value $y_f u_j$, where $y_f = F_{\mathbf{r}}(t_f)$ is the total ray opacity [S1, unofficial].
3. **Rewrite Inversion Equation:** Solve for $t$ such that $F_{\mathbf{r}}(t) = y_f u_j$ [S1, unofficial]. Rewrite the equation to isolate the density integral:
   $$ -\log(1 - y_f u_j) = \int_{t_{r_1}}^t \sigma_{\mathbf{r}}(s) ds $$
   [S1, unofficial]
4. **Find Bin:** Evaluate the piecewise quadratic integral approximation at all knots to identify the specific bin $[t_n, t_{n+1}]$ containing the solution $t$ for each sample [S1, unofficial].
5. **Solve for $t$:** Within the identified bin, solve the resulting linear or quadratic equation to find the exact sample position $t$ [S1, unofficial]. The solution $t$ is a differentiable function of the density field $\sigma_{\mathbf{r}}$ [S1, unofficial]. Explicit closed-form solutions for $t$ are provided in the supplementary materials to ensure numerical stability [S1, unofficial].
6. **Evaluate Radiance:** Evaluate the radiance $c_{\mathbf{r}}(t)$ at each computed sample position $t$ [S1, unofficial].
7. **Accumulate Color:** Accumulate the color estimate $\hat{C}(\mathbf{r}) = \frac{1}{k} \sum_{j=1}^k c_{\mathbf{r}}(t_j)$ [S1, unofficial].

**Parameters:**
- Number of samples per ray ($k$): 32 [S1, unofficial].
- Number of knots ($m$): 256 [S1, unofficial].
- Activation function for density field: Softplus with $\beta = 10$ [S1, unofficial].

**Pitfalls:**
- Using ReLU activation for the density field can result in zero gradients, hindering training [S1, unofficial].
- Numerical stability in the inversion step requires the explicit formulae for $t$ provided in the supplementary materials [S1, unofficial].

## Subtopics

### Defensive Sampling
A sampling strategy modifying the density to include a constant background density $\epsilon$ to prevent gradient outliers when $\sigma_t$ is near zero [S2]. The defensive sampling density is $p_{\text{def}}(t) = (\sigma_t(t) + \epsilon) T_\epsilon(t)$ [S2]. This bounds the problematic term by $\frac{1}{\sigma_t(t) + \epsilon} \leq \frac{1}{\epsilon}$ [S2]. However, with $p_{\text{def}}$, non-unit sampling weights compound over the length of the path, which is problematic in volumetric rendering where long paths are common [S2]. When using path replay backpropagation, defensive sampling must either be used for incident radiance terms (injecting variance) or additional samples must be drawn (increasing cost) [S2].

## Operating characteristics
**Time and Memory Complexity:**
- Time complexity is dominated by evaluating the density field at $m$ knots to build the CDF approximation, and solving for $k$ samples per ray [G]. Memory complexity is proportional to the number of knots $m$ and the number of rays processed in a batch [G].

**Measured Performance:**
- In the 'foggy' density field test, 32 samples matched the baseline performance of 128 samples [S1, unofficial].
- In the 'Glass and wall' and 'Wall' density fields, 4 samples matched the baseline performance [S1, unofficial].
- The method uniformly outperformed baselines in variance tests [S1, unofficial].

**Strengths and Limitations:**
- **Strengths:** Lower variance compared to naive importance sampling [S1, unofficial]. End-to-end differentiability without auxiliary networks [S1, unofficial]. Computational advantages over basic volume rendering algorithms [S1, unofficial].
- **Limitations:** Requires careful implementation of the inverse CDF to ensure numerical stability [S1, unofficial]. Piecewise constant approximation was faster but delivered worse rendering quality compared to piecewise linear [S1, unofficial].

**When to Use:**
- When differentiable volume rendering is required without the overhead of hierarchical sampling or auxiliary networks [S1, unofficial].
- When lower variance is critical for training stability [S1, unofficial].

**When Not to Use:**
- When defensive sampling is required, be aware of the compounding weight issue [S2].

## Background
Reparameterized Volume Sampling was introduced in the paper "Differentiable Rendering With Reparameterized Volume Sampling" [S1, unofficial]. It is part of the broader family of reparameterization estimators for gradient estimation in differentiable rendering [S1, unofficial]. The method addresses the challenge of computing gradients with respect to scene parameters (like density fields) in volume rendering by transforming the sampling distribution to be dependent on the parameters, allowing the use of the reparameterization trick [S1, unofficial].

## Sources
[S1] Differentiable Rendering With Reparameterized Volume Sampling, https://openreview.net/pdf?id=zHSaBQtj-l, fetched 2026-10-29 (unofficial)
[S2] Unbiased inverse volume rendering with differential trackers, https://doi.org/10.1145/3528223.3530073, fetched 2026-11-01
