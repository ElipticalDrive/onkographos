# ConfEviSurrogate

Also called: Conformal CNN Surrogate with Normal Inverse-Gamma Head

## Overview
ConfEviSurrogate addresses the lack of calibrated uncertainty bounds in Convolutional Neural Network (CNN) surrogates for scientific volume data [S1, unofficial]. It replaces the standard output layer with a four-parameter Normal Inverse-Gamma head to separate aleatoric and epistemic uncertainty in a single forward pass, followed by a conformal prediction calibration step to provide finite-sample coverage guarantees for prediction intervals [S1, unofficial]. Unlike sibling methods that rely on Monte Carlo Dropout or deep ensembles, it offers significantly faster inference while achieving the highest voxel-level correlation between predicted uncertainty and true error on volumetric datasets [S1, unofficial].

## How it works
**Inputs:** Training dataset of input parameters and ground-truth volumetric outputs, plus a held-out calibration dataset for conformal calibration [S1, unofficial].
**Outputs:** A trained CNN surrogate model that, for any new input, outputs a predicted mean volume and a set of parameters defining the predictive distribution, along with calibrated prediction intervals [S1, unofficial].
**Data Structures:**
- **CNN Backbone:** A convolutional architecture that processes input parameters and generates feature maps. The architecture generates full-volume predictions rather than point queries [S1, unofficial].
- **Normal Inverse-Gamma (NIG) Head:** A final layer that outputs four parameters per voxel [S1, unofficial].
**Algorithm Steps:**
1. **Feature Extraction:** Pass the input parameters through the CNN backbone to extract volumetric feature representations [S1, unofficial].
2. **Parameter Prediction:** Apply the NIG head to the feature maps to predict the four parameters for each voxel in the output volume [S1, unofficial].
3. **Uncertainty Decomposition:** The NIG head separates aleatoric and epistemic uncertainty in a single forward pass [S1, unofficial].
4. **Training Loss:** Optimize the model using the negative log-likelihood of the Normal Inverse-Gamma distribution [S1, unofficial].
5. **Conformal Calibration:** Compute non-conformity scores on the held-out calibration set, determine the quantile corresponding to the desired coverage level, and adjust the prediction intervals to ensure finite-sample coverage guarantees [S1, unofficial].
**Formulas:** Not given in the sources.
**Parameters:** Not given in the sources.
**Edge Cases and Pitfalls:**
- The CNN architecture generates full-volume predictions rather than point queries [S1, unofficial].
- Conformal calibration requires a held-out calibration set that may be unavailable for data-scarce simulations [S1, unofficial].

## Subtopics

### [Bayesian Inference Surrogate Framework](11307-bayesian-inference-surrogate-framework.md)
This method shifts attention from predicting outputs to characterizing which input parameters produce a given output feature. It trains a surrogate model, then applies Bayesian inference to obtain the posterior distribution over parameters conditioned on a user-specified spatial feature. It builds on [ConfEviSurrogate](10417-confevisurrogate.md), which addresses uncalibrated uncertainty in CNN surrogates, by focusing on inverse parameter estimation using a Fisher Information Matrix prior for computational efficiency.

## Operating characteristics
- **Time Complexity:** Uncertainty estimation takes 0.03–0.36 s per inference, significantly faster than Monte Carlo Dropout (0.83–25.17 s) and deep ensembles (1.60–3.00 s) [S1, unofficial].
- **Memory Complexity:** Generates full-volume predictions, requiring memory proportional to the output volume size (e.g., $192 \times 96 \times 96$ for MPAS-Ocean) [S1, unofficial].
- **Measured Performance:** On three datasets (MPAS-Ocean at $192 \times 96 \times 96$, Nyx at $256^3$, CloverLeaf3D at $64^3$), ConfEviSurrogate achieved the highest voxel-level correlation between predicted uncertainty and true error, outperforming Monte Carlo Dropout and deep ensembles [S1, unofficial].
- **Strengths:** Single forward pass for uncertainty; calibrated prediction intervals; fast inference; high correlation with true error [S1, unofficial].
- **Limitations:** Requires a held-out calibration set; full-volume output increases memory usage; extension to higher-dimensional parameter spaces is an open challenge [S1, unofficial].
- **When to Use:** When calibrated uncertainty bounds are critical for scientific volume surrogates and computational efficiency is a priority [S1, unofficial].
- **When Not to Use:** When data scarcity prevents the creation of a calibration set or when point-query predictions are sufficient [S1, unofficial].

## Background
ConfEviSurrogate was introduced to address the lack of calibrated uncertainty bounds in CNN surrogates for scientific volume data [S1, unofficial]. It builds on the principle of using probabilistic heads (Normal Inverse-Gamma) to model uncertainty and integrates conformal prediction to ensure statistical validity of the uncertainty estimates [S1, unofficial].

## Sources
[S1] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
