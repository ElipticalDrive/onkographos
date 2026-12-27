# Uniform and Gaussian Noise Models
Also called: Parametric statistical models for uncertainty visualization
## Overview
Uniform and Gaussian Noise Models are parametric statistical methods used to visualize uncertainty in differentiable volume rendering by approximating ensemble sample distributions with a uniform or Gaussian distribution [S1]. They differ from [Nonparametric Uncertainty Modeling for DVR](5230-nonparametric-uncertainty-modeling-for-dvr.md) by assuming a specific parametric form rather than using empirical quantiles [S1].
## How it works
**Inputs and Outputs:**
- Input: A set of ensemble noise samples for each voxel or pixel [G].
- Output: Visualized uncertainty using parametric distributions (Uniform or Gaussian) characterized by mean and width or variance [S1].
**Data Structures:**
Not given in the sources.
**Steps:**
1. Collect ensemble noise samples for the target voxel or pixel [G].
2. Estimate the mean ($\mu$) and width (for Uniform) or variance ($\sigma^2$, for Gaussian) directly from these noise samples [S1].
3. Construct the parametric distribution using the estimated parameters [G].
4. Visualize the uncertainty based on this distribution [S1].
**Formulas:**
Standard sample estimators are used to compute the parameters from the ensemble samples [G]:
- Mean: $\mu = \frac{1}{N} \sum_{i=1}^{N} x_i$
- Width (Uniform): $w = \max(x_i) - \min(x_i)$
- Variance (Gaussian): $\sigma^2 = \frac{1}{N} \sum_{i=1}^{N} (x_i - \mu)^2$
where $x_i$ are the noise samples and $N$ is the sample count [G].
**Parameters:**
For Gaussian models, the variance estimated from noise samples is a critical parameter [S1]. Adjusting this variance can significantly improve classification results [S1]. For Gaussian Mixture Models (GMMs, a related parametric approach mentioned in the same context), four Gaussians per mixture are used, consuming memory comparable to eight quantiles in nonparametric models [S1].
**Edge cases and pitfalls:**
The RMSE of the visualization is sensitive to the choice of parameter values for these parametric models [S1]. In the Osirix OBELIX dataset, visualizations using uniform and Gaussian noise models resulted in thicker bone rendering and failed to localize the right-kidney classification compared to the quantile mean technique [S1]. The mean-field approach loses significant information near kidneys, which parametric models also struggle with if parameters are not tuned [S1].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def estimate_uniform_params(samples):
    mean = sum(samples) / len(samples)
    width = max(samples) - min(samples)
    return mean, width

def estimate_gaussian_params(samples):
    mean = sum(samples) / len(samples)
    variance = sum((x - mean) ** 2 for x in samples) / len(samples)
    return mean, variance

def visualize_uncertainty(samples, model_type='gaussian'):
    if model_type == 'uniform':
        mu, w = estimate_uniform_params(samples)
        opacity = min(1.0, w / scale)  # Map width to opacity via transfer function [G]
    elif model_type == 'gaussian':
        mu, sigma2 = estimate_gaussian_params(samples)
        opacity = min(1.0, sigma2 / scale)  # Map variance to opacity via transfer function [G]
    return opacity
```
## Subtopics

### [Nonparametric Uncertainty Modeling for DVR](5230-nonparametric-uncertainty-modeling-for-dvr.md)
Nonparametric Uncertainty Modeling for DVR represents volumetric uncertainty using empirical quantiles rather than parametric distributions, enabling accurate visualization of asymmetric or multimodal noise distributions. It differs from its parent method by avoiding distributional assumptions, thereby capturing complex statistical structures that parametric models fail to represent. Choose it when ensemble samples exhibit asymmetric or multimodal distributions that violate parametric assumptions.

## Operating characteristics
The method provides simple parametric assumptions, and adjusting Gaussian variance can significantly improve classification results [S1]. However, it can result in thicker bone rendering and fail to localize specific structures (e.g., right-kidney) compared to nonparametric quantile techniques [S1]. The RMSE is sensitive to parameter choice [S1]. Memory requirements for pure Uniform/Gaussian models are not given in the sources, though related GMMs consume memory equal to three times the number of Gaussians [S1]. When to use or not use the method is not given in the sources.
## Background
The method originated in the context of Direct Volume Rendering with Nonparametric Models of Uncertainty, where parametric models (Uniform and Gaussian) were used as baselines or alternatives to nonparametric quantile-based approaches [S1]. The method was evaluated on the Osirix OBELIX dataset for bone and kidney classification [S1].
## Sources
[S1] Direct Volume Rendering with Nonparametric Models of Uncertainty, https://doi.org/10.1109/tvcg.2020.3030394, fetched 2026-10-26
