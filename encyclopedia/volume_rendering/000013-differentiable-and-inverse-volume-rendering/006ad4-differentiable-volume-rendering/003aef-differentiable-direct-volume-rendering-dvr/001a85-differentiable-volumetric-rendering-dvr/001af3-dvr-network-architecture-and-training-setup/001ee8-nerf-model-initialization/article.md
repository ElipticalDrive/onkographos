# NeRF Model Initialization

Also called: NeRF MLP Setup, NeRF Network Initialization, NeRF Network Initialization & Query Function

## Overview
NeRF Model Initialization establishes the neural network architecture, positional encoding schemes, and sampling parameters required to train a Neural Radiance Field (NeRF) [S1, S2, unofficial]. It solves the problem of configuring the multi-layer perceptrons (MLPs) and data pipelines that map 3D coordinates and view directions to volume density and color [S2, unofficial].

## How it works
The initialization process configures the coarse and optional fine MLPs, along with a query function that applies positional encoding to inputs before network evaluation [S2, unofficial].

**Inputs:**
- Training arguments (`args`): containing hyperparameters for network depth, width, encoding resolution, and sampling strategy [S1, unofficial].
- Checkpoint paths (`ckpts`): optional list of file paths for loading pre-trained weights [S1, unofficial].

**Outputs:**
- `model`: The coarse MLP instance.
- `model_fine`: The fine MLP instance (if enabled).
- `network_query_fn`: A callable wrapper for network inference with encoding.
- `render_kwargs_train` / `render_kwargs_test`: Dictionaries configuring the rendering pipeline [S1, unofficial].

**Data Structures:**
- **MLP (`model`)**: A multi-layer perceptron with $D$ layers, width $W$, and skip connections [S1, S2, unofficial].
    - Input: Concatenated positional encoding of 3D coordinates (size `input_ch`) and optionally view directions (size `input_ch_views`) [S1, S2, unofficial].
    - Skip connections: Input is added to hidden layers at index `skips` (typically `[4]`) [S1, S2, unofficial].
    - Output: `output_ch` channels (typically 4: RGB + sigma) [S2, unofficial].
- **Positional Encoder (`embed_fn`)**: Maps 3D coordinates $\mathbf{x} \in \mathbb{R}^3$ to a higher-dimensional space using sine and cosine functions at frequencies $2^b$ for $b \in [0, \text{multires}-1]$ [S1, S2, unofficial].
- **Directional Encoder (`embeddirs_fn`)**: Maps 2D view directions $\mathbf{d} \in \mathbb{R}^2$ (or $\mathbb{R}^3$ normalized) similarly, using `multires_views` [S1, S2, unofficial].

**Numbered Steps:**

1.  **Instantiate Positional Encoders:**
    - Create `embed_fn` for 3D coordinates using `get_embedder(args.multires, args.i_embed)` [S1, S2, unofficial].
    - If `args.use_viewdirs` is true, create `embeddirs_fn` for view directions using `get_embedder(args.multires_views, args.i_embed)` [S1, S2, unofficial].

2.  **Configure Network Parameters:**
    - Set `output_ch = 4` (RGB + volume density sigma) [S2, unofficial].
    - Set `skips = [4]` to add skip connections from input to the 4th hidden layer [S1, S2, unofficial].
    - Define `input_ch` based on the output dimension of `embed_fn` [S1, S2, unofficial].
    - Define `input_ch_views` based on the output dimension of `embeddirs_fn` if view directions are used [S1, S2, unofficial].

3.  **Initialize Coarse MLP (`model`):**
    - Call `init_nerf_model` with parameters:
        - `D = args.netdepth` (default 8) [S1, S2, unofficial].
        - `W = args.netwidth` (default 256) [S1, S2, unofficial].
        - `input_ch` and `input_ch_views` [S1, S2, unofficial].
        - `output_ch = 4` [S2, unofficial].
        - `skips = [4]` [S1, S2, unofficial].
        - `use_viewdirs = args.use_viewdirs` [S1, S2, unofficial].
    - This creates the primary network `model` [S1, unofficial].

4.  **Initialize Fine MLP (`model_fine`) (Optional):**
    - If `args.N_importance > 0`:
        - Create `model_fine` with `D = args.netdepth_fine` and `W = args.netwidth_fine` [S1, unofficial].
        - Add `model_fine` variables to the gradient tracking list `grad_vars` [S1, unofficial].

5.  **Define Query Function (`network_query_fn`):**
    - Define a function `network_query_fn(inputs, viewdirs, network_fn)` [S1, S2, unofficial].
    - This function calls `run_network(inputs, viewdirs, network_fn, embed_fn, embeddirs_fn, netchunk)` [S1, S2, unofficial].
    - `run_network` reshapes inputs, applies `embed_fn` to coordinates and `embeddirs_fn` to directions, concatenates them, and passes them through `network_fn` in batches of size `netchunk` (default $1024 \times 64$) [S1, S2, unofficial].

6.  **Configure Rendering Kwargs:**
    - **Train:** Create `render_kwargs_train` with:
        - `perturb = args.perturb` (default 1.0, jitter for sampling) [S1, unofficial].
        - `N_importance = args.N_importance` (default 0) [S1, unofficial].
        - `N_samples = args.N_samples` (default 64) [S1, unofficial].
        - `network_fn = network_query_fn` [S1, unofficial].
        - `network_fine = network_query_fn` (if fine model exists) [S1, unofficial].
        - `use_viewdirs = args.use_viewdirs` [S1, unofficial].
        - `white_bkgd` (background color assumption) [S1, unofficial].
        - `raw_noise_std = args.raw_noise_std` (default 0, recommended 1e0) [S1, unofficial].
    - **Test:** Create `render_kwargs_test` as a copy of train kwargs with `perturb=False` and `raw_noise_std=0.` [S1, unofficial].

7.  **Load Checkpoints (Optional):**
    - If `ckpts` list is provided:
        - Sort files containing 'model_' but not 'fine' or 'optimizer' [S1, unofficial].
        - Load weights into `model` using `model.set_weights(np.load(ft_weights, allow_pickle=True))` [S1, unofficial].
        - If a fine model exists, load corresponding weights using the filename pattern `'{}_fine_{}'.format(ft_weights[:-11], ft_weights[-10:])` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def get_embedder(multires, i_embed=1):
    """Returns a positional encoding function."""
    if i_embed == 1:
        def embed_fn(x):
            scales = [2**i for i in range(multires)]
            scaled_x = np.stack([x * scale for scale in scales], axis=-1)
            scaled_x = np.concatenate([scaled_x, scaled_x * np.pi], axis=-1)
            return np.sin(scaled_x)
        return embed_fn
    return lambda x: x

def init_nerf_model(D, W, input_ch, output_ch, skips, input_ch_views=None, use_viewdirs=False):
    """Initializes the MLP structure."""
    return {"type": "MLP", "D": D, "W": W, "input_ch": input_ch, "output_ch": output_ch, "skips": skips, "use_viewdirs": use_viewdirs}

def run_network(inputs, viewdirs, network_fn, embed_fn, embeddirs_fn, netchunk=1024*64):
    """Applies network to inputs in batches."""
    inputs_flat = np.reshape(inputs, [-1, inputs.shape[-1]])
    embedded = embed_fn(inputs_flat)
    if viewdirs is not None and network_fn.get("use_viewdirs"):
        viewdirs_flat = np.reshape(viewdirs, [-1, viewdirs.shape[-1]])
        embedded_views = embeddirs_fn(viewdirs_flat)
        final_input = np.concatenate([embedded, embedded_views], axis=-1)
    else:
        final_input = embedded
    outputs = []
    for i in range(0, final_input.shape[0], netchunk):
        batch = final_input[i:i+netchunk]
        batch_out = network_fn(batch)
        outputs.append(batch_out)
    return np.concatenate(outputs, axis=0)

def query_fn(inputs, viewdirs, network_fn, embed_fn, embeddirs_fn, netchunk):
    """Wrapper for network query."""
    return run_network(inputs, viewdirs, network_fn, embed_fn, embeddirs_fn, netchunk)

def initialize_nerf_model(args, ckpts=None):
    # 1. Instantiate encoders
    embed_fn = get_embedder(args.multires, args.i_embed)
    input_ch = embed_fn(np.zeros((1,3))).shape[-1]
    use_viewdirs = args.use_viewdirs
    input_ch_views = 0
    embeddirs_fn = None
    if use_viewdirs:
        embeddirs_fn = get_embedder(args.multires_views, args.i_embed)
        input_ch_views = embeddirs_fn(np.zeros((1,3))).shape[-1]
        
    # 2. Setup parameters
    output_ch = 4
    skips = [4]
    
    # 3. Init coarse model
    model = init_nerf_model(D=args.netdepth, W=args.netwidth, input_ch=input_ch, output_ch=output_ch, skips=skips, input_ch_views=input_ch_views, use_viewdirs=use_viewdirs)
    
    # 4. Init fine model if needed
    model_fine = None
    if args.N_importance > 0:
        model_fine = init_nerf_model(D=args.netdepth_fine, W=args.netwidth_fine, input_ch=input_ch, output_ch=output_ch, skips=skips, input_ch_views=input_ch_views, use_viewdirs=use_viewdirs)
        
    # 5. Define query function
    network_query_fn = lambda inputs, viewdirs: query_fn(inputs, viewdirs, model, embed_fn, embeddirs_fn, args.netchunk)
    
    # 6. Configure render kwargs
    render_kwargs_train = {'perturb': args.perturb, 'N_importance': args.N_importance, 'N_samples': args.N_samples, 'network_fn': network_query_fn, 'network_fine': network_query_fn if model_fine else None, 'use_viewdirs': use_viewdirs, 'white_bkgd': args.white_bkgd, 'raw_noise_std': args.raw_noise_std}
    render_kwargs_test = {**render_kwargs_train}
    render_kwargs_test['perturb'] = False
    render_kwargs_test['raw_noise_std'] = 0.
    
    # 7. Load checkpoints
    if ckpts:
        valid_ckpts = sorted([c for c in ckpts if 'model_' in c and 'fine' not in c and 'optimizer' not in c])
        for ft_weights in valid_ckpts:
            pass # model.set_weights(np.load(ft_weights, allow_pickle=True))
        if model_fine:
            pass # Load fine weights using pattern '{}_fine_{}'.format(ft_weights[:-11], ft_weights[-10:])
            
    return model, model_fine, render_kwargs_train, render_kwargs_test
```

**Parameters:**
- `multires`: Log2 of max frequency for positional encoding (3D location). Default: 10 [S1, unofficial].
- `netdepth`: Number of layers in the network. Default: 8 [S1, S2, unofficial].
- `multires_views`: Log2 of max frequency for positional encoding (2D direction). Default: 4 [S1, S2, unofficial].
- `netwidth`: Number of channels per layer. Default: 256 [S1, S2, unofficial].
- `N_samples`: Number of coarse samples per ray. Default: 64 [S1, unofficial].
- `output_ch`: Number of output channels (RGB + sigma). Default: 4 [S2, unofficial].
- `N_importance`: Number of additional fine samples per ray. Default: 0 [S1, unofficial].
- `netchunk`: Number of points sent through network in parallel. Default: $1024 \times 64$ [S2, unofficial].
- `perturb`: Jitter factor for sampling. Default: 1.0. Set to 0 for no jitter [S1, unofficial].
- `raw_noise_std`: Std dev of noise added to regularize sigma output. Default: 0. Recommended: 1e0 [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** Large `multires` values can lead to high-frequency oscillations and training instability if not properly regularized [G].
- **Boundaries:** The positional encoding assumes inputs are normalized or scaled appropriately; unbounded scenes may require contraction functions (as seen in [SNeRG++](2184-direct-voxel-grid-optimization-dvgo.md)) [S4, unofficial].

## Subtopics

### [NeRF-DS](13794-nerf-ds.md)
NeRF-DS is a surface-aware dynamic Neural Radiance Field designed to reconstruct and render images of objects undergoing rigid and non-rigid motions, specifically addressing the challenge of changing reflections on moving specular surfaces. It distinguishes itself from standard dynamic NeRFs by conditioning the radiance field on surface position and orientation in the observation space, allowing it to maintain distinct reflected colors for specular surfaces even when mapped to a common canonical space. Unlike siblings such as [ViiNeuS](18109-viineuS.md) which may focus on volumetric surface extraction, NeRF-DS explicitly models view-dependent appearance and reflection behavior through a specularity-aware radiance field.

### [ViiNeuS](18109-viineus.md)
ViiNeuS is a hybrid implicit surface learning method designed to efficiently initialize the signed distance field (SDF) for reconstructing large urban driving scenes from 2D street-view images with limited overlap. It distinguishes itself from its sibling [NeRF Model Initialization](1868-nerf-model-initialization.md) and related methods like [NeRF-DS](13794-nerf-ds.md) by modeling volumetric density and signed distance in two separate implicit fields, utilizing a self-supervised probabilistic density estimation strategy to sample points near the surface, and transitioning progressively from volumetric to surface representation without relying on geometric priors or LiDAR.

### Polygonal Mesh Sampling and Octahedral Initialization
- **Definition:** A variant that addresses slow and unstable convergence on tilted surfaces by replacing standard cube-based sampling with polygonal meshes [S3].
- **Steps:**
    1. Initialize a $128 \times 128 \times 128$ grid [S3].
    2. Select the center point of each grid along with its six neighboring grids (front, back, left, right, top, and bottom) to create polygonal meshes [S3].
    3. Use a regular octahedron with 20 faces (8 exterior, 12 interior) instead of standard cubes [S3].
    4. Define the ray $r(t) = o + td$, where $d = (\theta, \phi)$ is the viewing direction [S3].
    5. Calculate the intersection of the ray with the polygonal meshes; the intersection point serves as the sampling point [S3].
- **Formula:** Predicted color $\hat{C}(r)$ is calculated using volume rendering with fixed distance steps. Opacity $\alpha$ is predicted directly instead of volume density:
  $$ \hat{C}(r) = \sum_{i=1}^{N} T_i \alpha_i c_i, \quad T_i = \prod_{j=0}^{i-1} (1 - \alpha_j) $$
  [S3].

### SNeRG++ Grid Training
- **Definition:** A voxel grid model trained via volume rendering to reconstruct scenes, serving as the initial representation before hybridization. It uses deferred rendering to separate appearance into diffuse color and view-dependent features [S4, unofficial].
- **Steps:**
    1. Sample points along a ray: $x_i = o + t_i d$, where $o$ is ray origin and $d$ is direction [S4, unofficial].
    2. Calculate final view-dependent color by inputting diffuse color $C_d$, view-dependent features $F$, and ray direction $d$ into a miniature MLP, then add result to $C_d$ [S4, unofficial].
- **Formula:** Rendering weights $w_i$ are calculated as $w_i = \alpha_i T_i$, where transmittance $T_i = \prod_{j=1}^{i-1} (1-\alpha_j)$ and opacity $\alpha_i = 1-e^{-\sigma_i \delta_i}$. Here $\sigma_i$ is volumetric density, $\delta_i$ is spacing [S4, unofficial].
- **Parameter:** Contraction function: Applied to unbounded scenes to enhance modeling of regions far from center and facilitate ray marching. Defined on piecewise projection [S4, unofficial].

### SVD Prior Injection
- **Definition:** A TensoRF variant initialized by decomposing 2D projections of a MedNeRF density prior via SVD and injecting the rank-16 components into TensoRF tensor factors [S5, unofficial].
- **Steps:**
    1. Generate per-axis 2D projections of the MedNeRF density prior [S5, unofficial].
    2. Decompose these projections using SVD [S5, unofficial].
- **Parameter:** Prior regularization weight $\lambda_3$: Set to 0.1 for Method 10 (SVD-based variant) [S5, unofficial].
- **Layout:** TensoRF density planes shape: $[1, 16, 64, 64]$. TensoRF density lines shape: $[1, 16, 64, 1]$ [S5, unofficial].
- **Number:** On patient LIDC-IDRI-0001, Method 10 achieves a best-case error of 2.8% [S5, unofficial].
- **Comparison:** Unlike the prior-free approach (0.2% error), the SVD prior degrades reconstruction robustness (2.8% error), demonstrating that the generative prior is counterproductive [S5, unofficial].

### Prior-Guided Scalar TensoRF
- **Definition:** A TensoRF variant initialized with a coarse density prior derived from inverting a MedNeRF model on real DRRs, using a scalar mean density value for warm-starting [S5, unofficial].
- **Steps:**
    1. Invert MedNeRF latent code via photometric minimization on 3 real patient DRRs [S5, unofficial].
    2. Calculate the scalar mean of the resulting MedNeRF density field ($\mu = 0.0116$) [S5, unofficial].
    3. Warm-start TensoRF density planes and lines using this scalar mean [S5, unofficial].
    4. Train with a 4-term loss including a prior regularization term with weight $\lambda_3 = 0.01$ [S5, unofficial].
- **Pitfall:** The prior constrains initialization but not the full optimization trajectory, leading to high error at extreme thresholds (226% at 99th percentile) [S5, unofficial].
- **Number:** On patient LIDC-IDRI-0001, Method 9 achieves a best-case error of 0.9% [S5, unofficial].

### NeRF Mask Representation
- **Formula:** $M(r) = \int_{t_n}^{t_f} \omega(r(t))V(r(t)) dt$, where $V(r(t))$ is mask confidence score at location $r(t)$ obtained from voxel grids $V$, computed by trilinearly interpolating vertex values [S6].
- **Layout:** 3D voxel grid $V \in \mathbb{R}^{L \times W \times H}$. Each grid vertex stores a zero-initialized soft mask confidence score [S6].

### NeuS SDF Representation
- **Definition:** NeuS applies the signed distance function (SDF) rather than soft density to model the object surface within the NeRF framework explicitly. The object surface is represented as the zero-level set of the SDF modeled by a multi-layer perceptron (MLP) [S7].
- **Pitfall:** Recovering smooth and accurate surfaces using the density function (vanilla NeRF) is challenging, often producing noisy low-fidelity geometry approximation since it lacks sufficient constraints on its level sets [S7].

## Operating characteristics
- **Measured Performance:** Not given in the sources.
- **Strengths:** Flexible representation of complex scenes; view-dependent appearance modeling [S2, unofficial].
- **Limitations:** Slow training convergence compared to voxel-based methods; requires careful initialization and regularization [S7].
- **When to use:** High-quality novel view synthesis where geometry is secondary to appearance [S2, unofficial].
- **When not:** Real-time applications requiring explicit geometry or large-scale unbounded scenes without hybridization [S4, unofficial][S7].

## Background
- **Origin:** The method originates from the original NeRF paper (Mildenhall et al., 2020) and its associated codebase [S1, unofficial].
- **History:** The initialization scheme described in [S1, unofficial] became the standard reference implementation for NeRF training.

## Sources
[S1] bmild/nerf, https://github.com/bmild/nerf, fetched 2026-10-26 (unofficial)
[S2] YoujiaZhang/NeMF, https://github.com/YoujiaZhang/NeMF, fetched 2026-10-27 (unofficial)
[S3] UE4-NeRF: Neural Radiance Field for Real-Time Rendering of Large-Scale Scene, https://doi.org/10.48550/arXiv.2310.13263, fetched 2026-10-29
[S4] Voxel-Mesh Hybrid Representation for Real-Time View Synthesis, https://doi.org/10.48550/arxiv.2403.06505, fetched 2026-10-26 (unofficial)
[S5] Sparse-View Lung Nodule Volumetry from Digitally Reconstructed Radiographs via AReT: Anatomy-Regularized TensoRF, https://doi.org/10.48550/arxiv.2606.02639, fetched 2026-10-26 (unofficial)
[S6] Segment Anything in 3D with Radiance Fields, https://doi.org/10.1007/s11263-025-02421-7, fetched 2026-10-26
[S7] Anti-Aliased Neural Implicit Surfaces with Encoding Level of Detail, https://doi.org/10.1145/3610548.3618197, fetched 2026-10-27
