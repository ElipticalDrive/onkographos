# Shading Hyperparameters


## Overview
Shading Hyperparameters are configuration values used to control the appearance of volumetric materials during the shading phase of volume rendering [G]. They primarily govern the balance between ambient and diffuse lighting, as well as the intensity of gradient-based shading [G]. This method is a sub-component of [Primary Shading](12386-primary-shading.md), which handles the evaluation of direct and indirect lighting for traced voxel materials [G]. It differs from [Ray Casting and Fragment Shading](12415-ray-casting-and-fragment-shading.md) by focusing specifically on the lighting coefficients rather than the traversal or rasterization logic, and from [Basic Gas Rendering Algorithm](12423-basic-gas-rendering-algorithm.md) by providing tunable parameters for visual fidelity rather than a fixed physical model [G].

## How it works
The method consists of two distinct configurations: optimization-time shading schedules (used in neural implicit representations) and runtime gradient shading constants [G].

### Inputs and Outputs
- **Inputs**: Optimization step count (for schedule), `darkness` parameter (for gradient shading), random seed (for probabilistic switching) [G].
- **Outputs**: Ambient light color vector $\mathbf{l}_a$, diffuse light color vector $\mathbf{l}_\rho$, and shading scale/shift constants [G].

### Data Structures
No persistent data structures are required. The parameters are transient values computed per shading evaluation or per optimization step [G].

### Steps

#### 1. Optimization-Time Shading Schedule
Used during the training of neural radiance fields to stabilize convergence [G].

1. **Check Step Count**: Determine if the current optimization step $k$ is within the first 1,000 steps [S1, unofficial].
2. **Disable Diffuse (Early Steps)**: If $k \le 1000$:
   - Set ambient light color $\mathbf{l}_a = 1$ [S1, unofficial].
   - Set diffuse light color $\mathbf{l}_\rho = 0$ [S1, unofficial].
   - This effectively disables diffuse shading [S1, unofficial].
3. **Probabilistic Switching (Later Steps)**: If $k > 1000$:
   - Generate a random number $r \in [0, 1]$ [G].
   - If $r < 0.75$:
     - Set $\mathbf{l}_a = [0.1, 0.1, 0.1]$ [S1, unofficial].
     - Set $\mathbf{l}_\rho = [0.9, 0.9, 0.9]$ [S1, unofficial].
   - Else:
     - Set $\mathbf{l}_a = 1$ [S1, unofficial].
     - Set $\mathbf{l}_\rho = 0$ [S1, unofficial].
   - This enables diffuse shading 75% of the time [S1, unofficial].
4. **Textureless Shading Selection**: If diffuse shading is active ($\mathbf{l}_\rho > 0$):
   - Generate a random number $r' \in [0, 1]$ [G].
   - If $r' < 0.5$:
     - Set albedo $\rho = 1$ (textureless shading) [S1, unofficial].
   - Else:
     - Use the material's texture-based albedo $\rho$ [G].
   - Textureless shading is chosen with probability 0.5 when shading is on [S1, unofficial].

#### 2. Gradient Shading Constants Setup
Used in CUDA-based volume mappers to control shading intensity based on a darkness parameter [G].

1. **Input**: Receive `darkness` parameter $d$, where $d \in [0.0, 1.0]$ [S2, unofficial].
2. **Calculate Scale**: Set `gradShadeScale` $S = d$ [S2, unofficial].
3. **Calculate Shift**: Set `gradShadeShift` $T = 1.0 - d$ [S2, unofficial].

### Formulas
- **Ambient/Diffuse Switch**:
  $$
  (\mathbf{l}_a, \mathbf{l}_\rho) = \begin{cases} 
  (1, 0) & \text{if } k \le 1000 \\
  ([0.1,0.1,0.1], [0.9,0.9,0.9]) & \text{if } k > 1000 \land r < 0.75 \\
  (1, 0) & \text{if } k > 1000 \land r \ge 0.75
  \end{cases}
  $$
  Where $r$ is a uniform random number in $[0,1]$ [G].

- **Textureless Probability**:
  $$
  \rho = \begin{cases} 
  1 & \text{if } \mathbf{l}_\rho > 0 \land r' < 0.5 \\
  \rho_{\text{texture}} & \text{otherwise}
  \end{cases}
  $$
  Where $r'$ is a uniform random number in $[0,1]$ [G].

- **Gradient Constants**:
  $$
  S = d, \quad T = 1.0 - d
  $$
  Where $d$ is the `darkness` parameter [S2, unofficial].

### Parameters
- **`darkness`**: A float value between 0.0 and 1.0 controlling shading intensity and bias. Default value is 0.605f [S2, unofficial].
- **`gradShadeScale`**: Output scale factor for gradient shading [S2, unofficial].
- **`gradShadeShift`**: Output shift factor for gradient shading [S2, unofficial].

### Edge Cases and Pitfalls
- **Precision**: The probabilistic switching relies on uniform random number generation [G].
- **Boundary Conditions**: The `darkness` parameter is strictly bounded to $[0.0, 1.0]$ [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_shading_hyperparameters_optimization(step_count, rng):
    """
    Computes lighting coefficients for neural radiance field optimization.
    
    Args:
        step_count (int): Current optimization step.
        rng (Random): Random number generator instance.
        
    Returns:
        tuple: (l_a, l_rho, use_textureless)
            l_a: float or list[float] Ambient light color
            l_rho: float or list[float] Diffuse light color
            use_textureless: bool
    """
    if step_count <= 1000:
        l_a = 1.0
        l_rho = 0.0
        use_textureless = False
    else:
        r = rng.random()
        if r < 0.75:
            l_a = [0.1, 0.1, 0.1]
            l_rho = [0.9, 0.9, 0.9]
        else:
            l_a = 1.0
            l_rho = 0.0
        
        if l_rho > 0:
            r_prime = rng.random()
            use_textureless = (r_prime < 0.5)
        else:
            use_textureless = False
            
    return l_a, l_rho, use_textureless

def compute_gradient_shading_constants(darkness):
    """
    Computes gradient shading scale and shift based on darkness parameter.
    
    Args:
        darkness (float): Value between 0.0 and 1.0.
        
    Returns:
        tuple: (gradShadeScale, gradShadeShift)
    """
    # Validate input range [G]
    if not (0.0 <= darkness <= 1.0):
        raise ValueError("darkness must be between 0.0 and 1.0")
        
    gradShadeScale = darkness
    gradShadeShift = 1.0 - darkness
    
    return gradShadeScale, gradShadeShift
```

## Subtopics

### Gradient Shading Constants Setup
A specific configuration variant used in CUDA volume rendering implementations [S2, unofficial]. It maps a single `darkness` parameter (default 0.605f) into two constants: `gradShadeScale` (equal to `darkness`) and `gradShadeShift` (equal to `1.0 - darkness`) [S2, unofficial]. This linear mapping controls the bias and intensity of gradient-based shading effects [S2, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources [G].
- **Memory Complexity**: Not given in the sources [G].
- **Performance**: Not given in the sources [G].
- **Strengths**: Not given in the sources [G].
- **Limitations**: Not given in the sources [G].
- **When to use**: Not given in the sources [G].
- **When not to use**: Not given in the sources [G].

## Background
The concept of shading hyperparameters in the context of optimization schedules originates from **DreamFusion: Text-to-3D using 2D Diffusion** (Poole et al., 2022), which introduced the strategy of disabling diffuse shading in early training steps and probabilistically switching ambient/diffuse weights to improve the quality of text-to-3D generation [S1, unofficial]. The gradient shading constants variant appears in the **CUDAVolumeRendering** library by finetjul, where they are used to control shading intensity in CUDA-accelerated volume rendering [S2, unofficial].

## Sources
[S1] DreamFusion: Text-to-3D using 2D Diffusion, https://doi.org/10.48550/arxiv.2209.14988, fetched 2026-10-27 (unofficial)
[S2] finetjul/CUDAVolumeRendering, https://github.com/finetjul/CUDAVolumeRendering, fetched 2026-10-27 (unofficial)
