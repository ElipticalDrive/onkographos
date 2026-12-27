# Distribution Families for Differentiable Rendering

Also called: Differentiable Sigmoids, Soft CDF/PDF Families

## Overview
This family provides a collection of parametric cumulative distribution functions (CDFs) and their corresponding probability density functions (PDFs) used as differentiable classification functions in volume rendering [S1]. The fundamental principle is that the classification function $C(x)$ is defined as the CDF $F(x)$ of a specific probability distribution [S1].

## Shared principles
All methods in this family share the core mechanism of evaluating a classification function $C(\mathbf{x})$ for each sample point $\mathbf{x}$ in the volume to produce optical properties [G].

The corresponding PDF $f(x)$ is defined as the derivative of the CDF: $f(x) = \frac{d}{dx} F(x)$ [S1].
A reversed CDF is defined as $F_{\text{Rev.}}(x) = 1 - F(-x)$ [S1]. For symmetric distributions, $F_{\text{Rev.}} = F$ [S1].
A square-root distribution $F_{\text{sq}}$ is defined in terms of $F$ as in Equation (5) of the full paper [S1].

## Subtopics

### Gaussian
*   **Formula:** $F(x) = \frac{1}{2} \left[ 1 + \text{erf}\left( \frac{x}{\sqrt{2}} \right) \right]$ [S1]
*   **Link:** [Gaussian Mixture Models](15189-gaussian-mixture-models.md)

### Laplace
*   **Formula:**
    $$ F(x) = \begin{cases} \frac{1}{2} \exp(x) & \text{if } x \le 0 \\ 1 - \frac{1}{2} \exp(-x) & \text{if } x \ge 0 \end{cases} $$
    [S1]
*   **Link:** [Probabilistic Classification Model for Volume Data](9279-probabilistic-classification-model-for-volume-data.md)

### Logistic
*   **Formula:** $F(x) = \frac{1}{1 + \exp(-x)}$ [S1]
*   **Link:** [Statistical Metrics-based Transfer Function](9488-statistical-metrics-based-transfer-function.md)

### Hyperbolic Secant / Gudermannian
*   **Formula:** $F(x) = \frac{2}{\pi} \arctan\left( \exp\left( \frac{\pi x}{2} \right) \right)$ [S1]
*   **Link:** [Information-based Transfer Function Fusion](8593-information-based-transfer-function-fusion.md)

### Cauchy
*   **Formula:** $F(x) = \frac{1}{\pi} \arctan(x) + \frac{1}{2}$ [S1]
*   **Link:** [Clustering-Based Gray-Gradient Transfer Function](5458-clustering-based-gray-gradient-transfer-function.md)

### Reciprocal
*   **Formula:** $F(x) = \frac{x}{2 + 2|x|} + \frac{1}{2}$ [S1]
*   **Link:** [Support Vector Machine (SVM) Classification](6287-support-vector-machine-svm-classification.md)

### Heaviside
*   **Formula:**
    $$ F(x) = \begin{cases} 0 & \text{if } x < 0 \\ 1 & \text{otherwise} \end{cases} $$
    [S1]
*   **Link:** [Split Conformal Prediction Calibration](15187-split-conformal-prediction-calibration.md)

### Gumbel-Max
*   **Formula:** $F(x) = \exp(-\exp(-x))$ [S1]
*   **Link:** [Probabilistic and Statistical Modeling](5932-probabilistic-and-statistical-modeling.md)

### Uniform
*   **Formula:**
    $$ F(x) = \begin{cases} 0 & \text{if } x < -1 \\ 0.5 \cdot (1 + x) & \text{if } -1 \le x \le 1 \\ 1 & \text{otherwise} \end{cases} $$
    [S1]
*   **Link:** [Probabilistic and Statistical Modeling](5932-probabilistic-and-statistical-modeling.md)

### Cubic Hermite
*   **Formula:** $F(x) = 3y^2 - 2y^3$, where $y := \frac{x+1}{2}$, defined on $[-1, 1]$ [S1]
*   **Link:** [Probabilistic and Statistical Modeling](5932-probabilistic-and-statistical-modeling.md)

### Levy
*   **Formula:** $F(x) = \sqrt{\frac{2}{\pi}} \Phi(x)$, where $\Phi$ is the CDF of the standard normal distribution [S1]
*   **Link:** [Probabilistic and Statistical Modeling](5932-probabilistic-and-statistical-modeling.md)

### Wigner Semicircle
*   **Formula:**
    $$ F(x) = \begin{cases} 0 & \text{if } x < -1 \\ \frac{1}{2} + \frac{1}{\pi} \left( x \sqrt{1-x^2} + \arcsin(x) \right) & \text{if } -1 \le x \le 1 \\ 1 & \text{otherwise} \end{cases} $$
    [S1]
*   **Link:** [Probabilistic and Statistical Modeling](5932-probabilistic-and-statistical-modeling.md)

### Gamma
*   **Formula:** $F(x) = \frac{\gamma(p, x)}{\Gamma(p)}$, where $\gamma(p, x)$ is the lower incomplete gamma function and $p > 0$ is the shape parameter [S1]
*   **Link:** [Probabilistic and Statistical Modeling](5932-probabilistic-and-statistical-modeling.md)

## Background
The use of distribution families for differentiable rendering was systematically explored in the context of Generalized Differentiable Rendering (GenDR) [S1]. The specific formulations for Cauchy, Reciprocal, Heaviside, Gumbel-Max, Uniform, Cubic Hermite, Levy, Wigner Semicircle, and Gamma are explicitly defined in this work [S1].

## Sources
[S1] GenDR: A Generalized Differentiable Renderer, https://doi.org/10.1109/cvpr52688.2022.00397, fetched 2026-10-26
