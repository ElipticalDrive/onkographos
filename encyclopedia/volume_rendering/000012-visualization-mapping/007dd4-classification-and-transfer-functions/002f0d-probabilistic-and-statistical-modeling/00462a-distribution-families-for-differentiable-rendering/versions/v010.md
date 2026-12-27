# Distribution Families for Differentiable Rendering

Also called: Differentiable Sigmoids, Soft CDF/PDF Families

## Overview
This family provides a collection of parametric cumulative distribution functions (CDFs) and probability density functions (PDFs) used as differentiable classification functions (sigmoids) in volume rendering and differentiable rendering pipelines [S1]. It solves the problem of defining smooth, gradient-friendly transitions between material classes or opacity boundaries, replacing non-differentiable hard thresholds [G]. What sets this family apart from its siblings is its explicit mathematical definition of diverse distribution shapes (e.g., Cauchy, Gumbel, Wigner) and their variants (reversed, square-root) to offer a wider range of transition profiles than standard logistic or Gaussian models alone [S1].

## Shared principles
Builds on the classification mechanism and optical property evaluation defined in [Probabilistic and Statistical Modeling](5932-probabilistic-and-statistical-modeling.md) [G].

## Subtopics

### Gaussian Distribution
Uses the standard normal CDF. Provides smooth, bell-shaped transitions [G]. Choose when symmetric, moderate tails are desired [G]. See [Gaussian Mixture Models](15189-gaussian-mixture-models.md).

### Cauchy Distribution
Uses the arctangent-based CDF $x \mapsto \frac{1}{\pi} \arctan(x) + \frac{1}{2}$ [S1]. Provides heavier tails than Gaussian, allowing for sharper central transitions with slower decay at the edges [G].

### Logistic Distribution
Uses the sigmoid function $x \mapsto \frac{1}{1 + \exp(-x)}$ [S1]. Similar to Gaussian but with slightly heavier tails [G]. Common default for differentiable rendering [G].

### Laplace Distribution
Uses the exponential-based CDF $x \mapsto \begin{cases} \frac{1}{2} \exp(x) & \text{if } x \le 0 \\ 1 - \frac{1}{2} \exp(-x) & \text{if } x \ge 0 \end{cases}$ [S1]. Provides sharper peaks and heavier tails than Gaussian [G].

### Hyperbolic Secant / Gudermannian
Uses the Gudermannian function $x \mapsto \frac{2}{\pi} \arctan\left(\exp\left(\frac{\pi}{2} x\right)\right)$ [S1]. Offers a smooth transition with specific tail properties distinct from logistic/Gaussian [G].

### Reciprocal Distribution
Defined as $x \mapsto \frac{x}{2 + 2|x|} + \frac{1}{2}$ [S1]. Provides a smooth, bounded transition with linear-like behavior near zero [G].

### Heaviside Distribution
The limit case $x \mapsto \begin{cases} 0 & \text{if } x < 0 \\ 1 & \text{otherwise} \end{cases}$ [S1]. Non-differentiable at 0, but often approximated by other family members for gradient-based optimization [G].

### Gumbel-Max / Gumbel-Min
Uses extreme value theory CDFs $x \mapsto e^{-e^{-x}}$ [S1]. Useful for modeling maximum/minimum operations in a differentiable manner [G].

### Uniform Distribution
Linear ramp $x \mapsto 0.5 \cdot (1 + x)$ on $[-1, 1]$, with $0$ if $x < -1$ and $1$ otherwise [S1]. Provides constant gradient within the transition region [G].

### Cubic Hermite
Polynomial interpolation $x \mapsto 3y^2 - 2y^3$ where $y := (x+1)/2$ on $[-1, 1]$ [S1]. Provides $C^1$ continuity with specific shape control [G].

### Exponential Distribution
Uses $x \mapsto 1 - e^{-x}$ [S1]. Asymmetric transition, useful for one-sided opacity buildup [G].

### Levy Distribution
Scaled standard normal CDF $x \mapsto \sqrt{\frac{2}{\pi}} \Phi(x)$ where $\Phi$ is the standard normal CDF [S1]. Variant with specific scaling properties [G].

### Wigner Semicircle
Defined as $x \mapsto \frac{1}{2} + \frac{1}{\pi} \left( x \sqrt{1-x^2} + \arcsin(x) \right)$ on $[-1, 1]$ [S1]. Provides a transition with zero derivative at the boundaries [G].

### Gamma Distribution
Uses the regularized lower incomplete gamma function $x \mapsto \frac{\gamma(p, x)}{\Gamma(p)}$ where $\gamma(p, x)$ is the lower incomplete gamma function and $p > 0$ is the shape parameter [S1]. Asymmetric, controlled by shape parameter $p > 0$ [G].

## Background
The family originates from the need for differentiable rendering engines to support gradient-based optimization of scene parameters and transfer functions [G]. The specific definitions and variants (including reversed and square-root forms) are detailed in the GenDR framework [S1]. The use of diverse distribution families allows for flexible modeling of material boundaries without relying on a single sigmoid shape [G].

## Sources
[S1] GenDR: A Generalized Differentiable Renderer, https://doi.org/10.1109/cvpr52688.2022.00397, fetched 2026-10-26
