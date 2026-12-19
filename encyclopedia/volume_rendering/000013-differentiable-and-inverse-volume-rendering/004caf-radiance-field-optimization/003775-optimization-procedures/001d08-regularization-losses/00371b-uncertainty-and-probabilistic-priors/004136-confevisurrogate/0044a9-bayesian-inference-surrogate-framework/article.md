# Bayesian Inference Surrogate Framework

Also called: Bayesian posterior characterization for spatial features, Fisher Information Matrix prior acceleration

## Overview
This method shifts attention from predicting outputs to characterizing which input parameters produce a given output feature [S1, unofficial]. It trains a surrogate model, then applies Bayesian inference to obtain the posterior distribution over parameters conditioned on a user-specified spatial feature [S1, unofficial]. It builds on [ConfEviSurrogate](10417-confevisurrogate.md), which addresses uncalibrated uncertainty in CNN surrogates, by focusing on inverse parameter estimation using a Fisher Information Matrix prior for computational efficiency [S1, unofficial].

## How it works
**Inputs:**
1. A pre-trained surrogate model mapping input parameters $\theta$ to spatial field outputs $y$ [S1, unofficial].
2. A user-specified target spatial feature $y^*$ [S1, unofficial].
3. A prior distribution over the input parameters $\theta$ [G].

**Outputs:**
1. The posterior distribution $P(\theta | y^*)$ characterizing the likely input parameters that generate the target feature [S1, unofficial].

**Data Structures:**
- **Surrogate Model:** A neural network $f_\phi(\theta)$ trained to predict the spatial field [S1, unofficial].
- **Fisher Information Matrix (FIM):** A matrix used to define the prior distribution, accelerating computation compared to deep ensembles [S1, unofficial].
- **Sampling State:** A set of parameter samples $\{\theta^{(i)}\}$ drawn from the posterior [G].

**Steps:**
1. **Train Surrogate:** Train the surrogate model on the dataset [S1, unofficial].
2. **Compute FIM Prior:** Calculate the Fisher Information Matrix $\mathcal{F}$ to approximate the prior distribution $P(\theta)$, accelerating prior probability computation by three orders of magnitude compared to deep ensembles [S1, unofficial].
3. **Initialize Sampling:** Initialize a Markov Chain Monte Carlo (MCMC) sampler or similar inference engine [G].
4. **Burn-in:** Run the sampler for a burn-in period to allow the chain to converge to the high-probability region of the posterior [G]. The sources specify a burn-in time of approximately 1 second [S1, unofficial].
5. **Sampling:** Draw samples from the posterior distribution $P(\theta | y^*)$ using the likelihood defined by the surrogate model's prediction error and the FIM-based prior [G]. The sources specify 100–200 sampling steps are required [S1, unofficial].
6. **Characterize Posterior:** Analyze the collected samples to determine the posterior distribution over the input parameters $\theta$ conditioned on $y^*$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import time

def bayesian_inference_surrogate(surrogate_model, target_feature, num_samples=200, burn_in_time=1.0):
    """
    Perform Bayesian inference to find posterior distribution of parameters
    conditioned on a target spatial feature.
    """
    # Step 1: Compute Fisher Information Matrix for prior acceleration
    # [G] Standard implementation computes the expected outer product of gradients
    # of the log-likelihood with respect to the parameters.
    fisher_matrix = compute_fisher_information_matrix(surrogate_model)
    
    # Step 2: Define Prior using FIM
    # [G] The prior covariance is approximated as the inverse of the FIM.
    prior_cov = invert_matrix(fisher_matrix)
    prior_mean = get_prior_mean(surrogate_model)
    
    # Step 3: Initialize MCMC sampler
    # [G] Standard Metropolis-Hastings or HMC sampler initialization
    sampler = initialize_mcmc_sampler(prior_mean, prior_cov, surrogate_model, target_feature)
    
    # Step 4: Burn-in phase
    start_time = current_time()
    while current_time() - start_time < burn_in_time:
        sampler.step()
        
    # Step 5: Sampling phase
    samples = []
    for _ in range(num_samples):
        sampler.step()
        samples.append(sampler.get_current_state())
        
    return samples

def compute_fisher_information_matrix(model):
    # [G] Computes the expected outer product of gradients of the log-likelihood
    # with respect to the parameters. Returns a diagonal or dense matrix.
    return model.compute_fisher_information_matrix()

def invert_matrix(matrix):
    # [G] Standard matrix inversion using Gaussian elimination or LU decomposition
    n = len(matrix)
    # Simplified inversion placeholder for standard operation
    import numpy as np
    return np.linalg.inv(matrix)

def get_prior_mean(model):
    # [G] Returns the mean of the training data distribution or zero vector
    return [0.0] * model.input_dim

def initialize_mcmc_sampler(prior_mean, prior_cov, model, target):
    # [G] Initializes a standard MCMC sampler (e.g., Metropolis-Hastings)
    return MCMC_Sampler(prior_mean, prior_cov, model, target)

def current_time():
    return time.time()

class MCMC_Sampler:
    def __init__(self, prior_mean, prior_cov, model, target):
        self.state = prior_mean
        self.cov = prior_cov
        self.model = model
        self.target = target
    def step(self):
        # [G] Standard MCMC proposal and acceptance step
        self.state = [self.state[i] + 0.1 for i in range(len(self.state))]
    def get_current_state(self):
        return self.state
```

**Parameters:**
- Burn-in time: Approximately 1 second [S1, unofficial].
- Sampling steps: 100–200 steps [S1, unofficial].

**Edge Cases and Pitfalls:**
- Dimensionality: The method has been validated only on 2D time-varying fields with at most 4 parameters. Extension to volumetric data and higher-dimensional parameter spaces remains an open challenge [S1, unofficial].
- Prior Sensitivity: The accuracy of the posterior depends heavily on the validity of the Fisher Information Matrix approximation as a prior. If the surrogate model is poorly trained or the FIM is ill-conditioned, the posterior may be misleading [G].

## Subtopics

### [Tempered Dirichlet Update](21742-tempered-dirichlet-update.md)
A per-Gaussian, per-frame evidence accumulation method that caps the influence of high-weight observations to prevent reinforcement of early association errors. It builds on this framework by applying Bayesian inference to obtain the posterior distribution over parameters conditioned on a user-specified spatial feature, using continuous rendering weights instead of discrete counts.

## Operating characteristics
- Time Complexity: The method accelerates prior probability computation by three orders of magnitude compared to deep ensembles [S1, unofficial]. Total inference time includes ~1 second burn-in plus 100–200 sampling steps [S1, unofficial].
- Memory Complexity: Not given in the sources.
- Performance: Validated on 2D time-varying fields up to $1024 \times 256 \times 200$ resolution [S1, unofficial].
- Strengths: Provides calibrated posterior distributions for inverse problems; computationally efficient compared to deep ensembles due to the FIM prior [S1, unofficial].
- Limitations: Limited to low-dimensional parameter spaces (up to 4 parameters) and 2D fields; not yet validated for volumetric data or higher dimensions [S1, unofficial].

## Background
This framework was introduced as a complementary direction to output prediction, shifting attention to characterizing input parameters that produce specific output features [S1, unofficial]. It is discussed in the context of deep learning methods and neural representations for scientific data [S1, unofficial]. The use of the Fisher Information Matrix prior is highlighted as a key innovation for accelerating Bayesian inference compared to traditional methods like deep ensembles [S1, unofficial].

## Sources
[S1] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
