# Adversarial Robustness Evaluation

Also called: Adversarial Attack Evaluation, BREN Ratio Analysis

## Overview
Adversarial Robustness Evaluation assesses the stability of reconstruction networks by measuring their sensitivity to small, targeted input perturbations [S1]. It quantifies output deviations relative to perturbation magnitude using the BREN ratio, distinguishing itself from standard fidelity metrics by targeting worst-case adversarial vulnerabilities rather than average-case reconstruction error [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Clean projection data $p$ and a trained reconstruction network $R$ [S1].
*   **Output:** BREN ratio, a scalar value indicating robustness [S1].

**Data Structures:**
*   Input vector $p \in \mathbb{R}^N$ [G].
*   Perturbation vector $e \in \mathbb{R}^N$ [G].
*   Clean reconstruction $I = R(p)$ and perturbed reconstruction $I' = R(p+e)$ [G].

**Method:**
1.  **Generate Perturbation:** Compute a perturbation $e$ bounded by a strength parameter $\epsilon$ such that $\|e\|_2 \le \epsilon$ [G].
2.  **Compute Reconstruction Error:** Calculate the L2-norm of the difference between clean and perturbed reconstructions: $\|R(p) - R(p+e)\|_2$ [G].
3.  **Compute Perturbation Norm:** Calculate the L2-norm of the perturbation: $\|e\|_2$ [G].
4.  **Calculate BREN Ratio:** Compute the ratio of the reconstruction error to the perturbation magnitude:
    $$ \text{BREN} = \frac{\|R(p) - R(p+e)\|_2}{\|e\|_2} $$
    The source evaluates this ratio across different perturbation strengths to assess network stability [S1].

**Parameters:**
*   Perturbation strength $\epsilon$: The upper bound on $\|e\|_2$. Typical values are not given in the sources [S1].
*   Reconstruction network $R$: The model being evaluated (e.g., AUTOMAP, MED-50, Deep MRI, MRI-VN) [S1].

**Edge Cases and Pitfalls:**
*   **Sparsity Corruption:** Adversarial perturbations can corrupt the sparsity of reconstructed images, causing artifacts that make feedforward data estimation inconsistent with original measurements [S1].
*   **Iterative Search Space:** In iterative reconstruction frameworks, perturbations may push solutions outside the feasible sparse solution space, complicating convergence [S1].

## Subtopics

### [Adversarial Attack on ACID Framework](16431-adversarial-attack-on-acid-framework.md)
Extends adversarial perturbation generation to the entire iterative ACID workflow, which combines deep reconstruction, compressed sensing, and analytic mapping. It sets itself apart by decomposing the system into modules keyed to projection data, neural network output, and image domain to account for feedback loops, making it suitable for evaluating multi-module iterative reconstruction systems.

### [Patch-based Adversarial Attack](21932-patch-based-adversarial-attack.md)
Introduces distortions confined to a region of limited area with unbounded intensity values instead of applying global low-intensity noise. It sets itself apart by exploiting the vulnerability of reconstruction networks to localized, high-magnitude perturbations that can manipulate distant rendered regions, making it suitable for assessing localized attack resilience.

## Operating characteristics
*   **Time Complexity:** Depends on the reconstruction network's inference time and the optimization cost to generate the adversarial perturbation [G].
*   **Memory Complexity:** Requires storing the clean and perturbed reconstructions and intermediate module states for iterative frameworks [G].
*   **Measured Performance:** AUTOMAP shows higher BREN ratios than MED-50, Deep MRI, and MRI-VN in CT and MRI experiments, indicating greater sensitivity to perturbations [S1].
*   **Strengths:** Quantifies worst-case stability via BREN ratios; identifies artifacts from sparsity corruption [S1].
*   **Limitations:** Computationally intensive due to perturbation optimization; sensitivity varies significantly across network architectures [G].
*   **When to Use:** Evaluating deep learning-based reconstruction networks where input perturbations could cause significant output deviations [S1].

## Background
The method originates from research into stabilizing deep tomographic reconstruction, specifically analyzing convergence and adversarial attacks in the context of medical imaging (CT and MRI) [S1]. It applies the BREN ratio to assess whether small perturbations in input data lead to proportionally small changes in the reconstructed output, ensuring that sparse solution spaces are not easily corrupted by noise [S1].

## Sources
[S1] Stabilizing deep tomographic reconstruction: Part B. Convergence analysis and adversarial attacks., https://doi.org/10.1016/j.patter.2022.100475, fetched 2026-10-26
