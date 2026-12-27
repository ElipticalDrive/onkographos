# Neural Transient Field (NeTF)
## Overview
Neural Transient Field (NeTF) is a neural modeling framework for Non-Line-of-Sight (NLOS) imaging that recovers the 5D transient function in both spatial location and direction, implicitly represented by a Multi-Layer Perceptron (MLP) [S1]. Unlike NeRF, which parametrizes input training data along lines (rays), NeTF parametrizes input training data on spherical wavefronts [S1]. It produces sharper edges for semi-occluded scenes and separates different parts of a mesh without adhesion, whereas methods like DLCT exhibit adhesion [S1].
## How it works
**Inputs and Outputs:**
*   **Input:** Sparse set of transient measurements captured by a Single-Photon Avalanche Diode (SPAD) at specific spots on a relay wall [S1].
*   **Output:** A 3D density volume implicitly represented by the MLP, which can be converted to a mesh via thresholding and Marching Cubes [S1].

**Data Structures:**
*   **MLP:** A Multi-Layer Perceptron (MLP) that implicitly represents the 5D transient function (spatial location and direction) as a 3D density volume [S1].
*   **Sampling Spots:** A set of 2D coordinates on the relay wall where measurements are taken [S1]. In experiments, this is often a grid (e.g., $256 \times 256$) [S1].

**Numbered Steps:**
1.  **Initialization:** Initialize the MLP parameters [G].
2.  **Sampling:** Sample points in the 5D space (3D position + 2D direction) consistent with the spherical wavefront parametrization of the NLOS process [S1].
3.  **MCMC Sampling:** Use Markov Chain Monte Carlo (MCMC) to account for sparse and unbalanced sampling in the transient field [S1].
4.  **Network Query:** Query the MLP with the sampled 5D coordinates to obtain the transient function values [S1].
5.  **Loss Calculation:** Compute the loss between the predicted transients and the measured transients at every measuring spot on the relay wall [S1].
6.  **Optimization:** Update MLP parameters to minimize the loss [S1].
7.  **Reconstruction:** After training, extract the 3D density volume [S1]. Map the volume to surfaces using thresholding followed by Marching Cubes [S1].

**Formulas:**
Not given in the sources.

**Parameters:**
*   **Sampling Grid:** $256 \times 256$ spots on the relay wall is used in reported experiments [S1].
*   **Down-sampling:** Tested down to $4 \times 4$ spots, though quality degrades [S1].

**Edge Cases and Pitfalls:**
*   **Confocal vs. Non-Confocal:** The current form of NeTF does not separately treat confocal and non-confocal setups [S1].
*   **Noise:** Brute-force Marching Cubes on the implicit volume may lead to noise on smooth surfaces [S1].
*   **Computational Cost:** Learning-based techniques like NeTF are substantially more computationally expensive than previous optimization techniques [S1].

## Subtopics

### Two-stage Training
A training strategy to address sampling bias (undersampling) in NLOS reconstruction by resampling detection spots based on reconstruction loss [S1]. It over-samples spots with high reconstruction loss to form a more balanced distribution, similar to solutions for long-tailed classification [S1]. It significantly reduces loss near undersampled spots, allowing recovery of fine details like bunny ears that are missing in one-stage training [S1].

## Operating characteristics
**Time and Memory Complexity:**
*   Learning-based techniques like NeTF are substantially more computationally expensive than previous optimization techniques [S1].
*   Denser samples produce higher quality reconstruction but lead to much higher computation overhead [S1].

**Measured Performance:**
*   **Confocal Bunny Dataset:** NeTF achieved a Mean Absolute Error (MAE) of 2.65 cm [S1].
    *   DLCT: 2.38 cm [S1].
    *   F-K: 2.43 cm [S1].
*   **Non-Confocal Bunny Dataset:** NeTF achieved an MAE of 7.45 cm [S1].
    *   FBP: 3.77 cm [S1].
    *   BP: 7.02 cm [S1].
*   **Non-Confocal Z Dataset:** NeTF achieved an MAE of 0.60 cm [S1].
    *   FBP: 0.46 cm [S1].
    *   BP: 3.21 cm [S1].

**Strengths and Limitations:**
*   **Strengths:** NeTF produces sharper edges for both front and back planes in semi-occluded scenes compared to Phasor Field (most sensitive to occlusions) and DLCT/F-K (can only recover one plane at high accuracy) [S1]. NeTF manages to separate different parts of a mesh, whereas DLCT exhibits adhesion between different parts [S1]. NeTF reconstruction incurs much lower noise than SOTA methods, similar to NeRF [S1]. It robustly handles silhouettes and semi-occlusions [S1].
*   **Limitations:** MAE does not fully reflect reconstruction quality; for example, on the Z letter scene, NeTF performs slightly worse than FBP in MAE but better preserves silhouettes [S1]. On the Indonesian dataset, Phasor Field produces the highest MAE but recovers many fine details missing in F-K and DLCT [S1].

**When to Use:**
*   Use when high-quality reconstruction of semi-occluded scenes is required, or when separating distinct parts of a mesh is critical [S1].
*   Use when robustness to occlusions and non-uniform albedo is needed [S1].

**When Not to Use:**
*   Use when computational efficiency is the primary constraint, as NeTF is substantially more expensive than optimization techniques [S1].
*   Use when confocal and non-confocal setups need to be handled distinctly, as NeTF does not currently separate them [S1].

## Background
NeTF was introduced as a novel neural modeling framework for NLOS imaging [S1]. It is analogous to Neural Radiance Fields (NeRF) but adapts the concept to NLOS by parametrizing input training data on spherical wavefronts rather than along lines (rays) [S1]. The method was tested on synthetic and real NLOS data, including the Bunny, Lucy, Indonesian, Bike, Letter Z, and semi-occluded scenes [S1].

## Sources
[S1] Non-line-of-Sight Imaging via Neural Transient Fields, https://doi.org/10.1109/tpami.2021.3076062, fetched 2026-10-26
