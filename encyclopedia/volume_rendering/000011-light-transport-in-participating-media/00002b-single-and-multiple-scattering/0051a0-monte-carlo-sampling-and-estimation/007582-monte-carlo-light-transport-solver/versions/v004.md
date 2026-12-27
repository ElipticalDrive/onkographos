# Monte-Carlo Light Transport Solver
## Overview
The Monte-Carlo Light Transport Solver estimates full global illumination (direct and indirect) in scenes represented by Gaussian surfels by performing Monte-Carlo estimation of a double integral over interaction points [S1]. It importance samples positions $x$ and $x'$ using the underlying Gaussian distributions [S1]. It is distinguished from its sibling [Hybrid Light Transport Solver](#hybrid-light-transport-solver) by stochastically estimating the entire light transport, whereas the hybrid solver factors out direct illumination to reduce variance [S1].
## How it works
The solver estimates the outgoing radiance by evaluating the double integral of light transport between Gaussian surfels [S1].

**Inputs and Outputs**
*   **Input:** A set of Gaussian surfels representing the scene, along with light source distributions and camera parameters [S1].
*   **Output:** Estimated radiance $L$ for each pixel or surfel [S1].

**Data Structures**
*   **Gaussian Surfel:** A structure containing the mean position $\mathbf{c}$, the $3 \times 3$ covariance matrix $\Sigma$, and scalar opacity $\alpha$ [G].
*   **Interaction Point:** A 3D position $\mathbf{x}$ sampled from a Gaussian distribution [G].

**Algorithm Steps**
1.  **Sample Interaction Points:** For each surfel pair, importance sample positions $x$ and $x'$ from their underlying Gaussian distributions [S1].
2.  **Estimate Double Integral:** Evaluate the integrand at the sampled points to estimate the double integral using Monte-Carlo estimation [S1].
3.  **Accumulate Samples:** Average the contributions over $N$ independent samples to estimate the final radiance [G].

**Parameters**
*   **Time Step ($\Delta t$):** A parameter used in the progressive refinement context where this solver is embedded. In experiments, $\Delta t = 64$ was used [S1].
*   **Number of Samples ($N$):** The number of Monte-Carlo samples per surfel pair. Not given in the sources.

**Edge Cases and Pitfalls**
*   **High Variance:** The pure Monte-Carlo solver produces higher variance than hybrid approaches, especially in scenes with complex lighting or occlusions [S1].
*   **Computational Cost:** Convergence can be slow. For example, solving the full light transport with progressive refinement alone would theoretically require $0.0183\,\text{s} \times 100\text{K} \approx 0.5\,\text{hours}$ to converge, and the Monte-Carlo solver adds overhead due to stochastic estimation [S1].
*   **Geometric Sensitivity:** The method can be sensitive to geometric changes due to the constant outgoing radiance assumption in certain contexts [S1].
## Subtopics

### Hybrid Light Transport Solver
A hybrid approach that first applies progressive refinement to estimate outgoing radiance from all light sources to all other kernels (conceptually similar to direct light factorization and light tracing), and then applies the Monte-Carlo solver to estimate indirect illumination [S1]. It factors out direct illumination from the light transport equation and solves the remaining indirect illumination using progressive refinement [S1]. This approach is more efficient and has lower variance for similar compute time compared to the pure Monte-Carlo solver estimating full global illumination [S1]. It reduces variance significantly at the cost of slightly more computation time [S1]. If progressive refinement were applied to the entire light transport, convergence would theoretically require $0.0183\,\text{s} \times 100\text{K} \approx 0.5\,\text{hours}$ [S1].

## Operating characteristics
*   **Time Complexity:** Higher than hybrid solvers. Training time increases by 35.77% compared to the hybrid solver [S1].
*   **Memory Complexity:** Not given in the sources. [G]
*   **Measured Performance:** On the "ComplexBall" scene, the pure Monte-Carlo solver decreased PSNR by 0.25 dB and increased training time by 35.77% compared to the hybrid solver [S1].
*   **Strengths:** Conceptually simple implementation of the double integral [S1].
*   **Limitations:** High variance; slow convergence; sensitive to geometric changes due to the constant outgoing radiance assumption in some contexts [S1].
*   **When to Use:** When a baseline for comparison is required or when full global illumination estimation is needed despite higher variance [S1].
*   **When Not to Use:** When low variance and fast convergence are critical, in which case the Hybrid Light Transport Solver is preferred [S1].
## Background
The method is introduced in the context of differentiable light transport with Gaussian surfels for efficient relighting and geometry reconstruction [S1]. It draws inspiration from light cuts and radiosity methods, adapting them to the differentiable rendering framework [S1]. The approach was presented in the paper "Differentiable Light Transport with Gaussian Surfels via Adapted Radiosity for Efficient Relighting and Geometry Reconstruction" [S1].
## Sources
[S1] Differentiable Light Transport with Gaussian Surfels via Adapted Radiosity for Efficient Relighting and Geometry Reconstruction, https://doi.org/10.1145/3763305, fetched 2026-10-27
