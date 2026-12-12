# Patch-Based Entropy for Ray Emitting
Also called: PERE

## Overview
Patch-Based Entropy for Ray Emitting (PERE) is a ray emission strategy that assigns more rays to image patches with intricate textures (high entropy) and fewer to smooth backgrounds, to avoid wasting rays on masked regions and improve texture extraction [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A set of masked images $\mathcal{I} = \{I_1, I_2, \dots, I_N\}$, where masked pixels are replaced with a default RGB value of $(96, 96, 96)$ [S1]. Each image $I_i$ has height $H$ and width $W$ [S1].
*   **Parameters:**
    *   $l$: Square patch side length [S1].
    *   $M$: Maximum color value (e.g., $255$ for $8$-bit images) [S1].
    *   $\mathcal{N}_p$: Assumed averaged number of rays per patch (hyper-parameter) [S1].
    *   $W_{min}$: Weight threshold guaranteeing each patch receives at least one ray [S1].
*   **Output:** The integer ray count $\mathcal{N}_k$ assigned to each patch $P_k$ [S1].

**Data Structures**
*   **Patches:** The image is divided into $K = \frac{H \times W}{l^2}$ non-overlapping square patches [S1].
*   **Entropy Map:** A scalar entropy value $H(P_k)$ computed per patch [S1].

**Steps**
1.  **Patch Division:** Divide each input image $I_i$ into gridded square patches of size $l \times l$ [S1]. The total number of patches is $K = \frac{H \times W}{l^2}$ [S1].
2.  **Frequency Calculation:** For the $k$-th patch, calculate the relative frequency of pixel value $m$ in channel $j$:
    $$p_k^{(j)}(m) = \frac{1}{l^2} \sum_{n=1}^{l^2} \mathbb{I}(x_n = m)$$
    where $x_n$ is the intensity of the $n$-th pixel in the patch, and $\mathbb{I}$ is the indicator function [S1].
3.  **Entropy Calculation:** Calculate the patch entropy $H(P_k)$ across all $3$ channels ($j=1..3$) and color values ($m=1..M$):
    $$H(P_k) = - \sum_{j=1}^3 \sum_{m=1}^M p_k^{(j)}(m) \log p_k^{(j)}(m)$$
    The source does not specify the logarithm base [S1]. The base does not change relative weight ordering [G]. By standard mathematical convention, terms where $p_k^{(j)}(m) = 0$ evaluate to $0$ [G].
4.  **Weight Normalization:** Compute the information-density weight for patch $P_k$:
    $$W(P_k) = \frac{H(P_k)}{\sum_{k=1}^K H(P_k)}$$
    [S1].
5.  **Ray Count Determination:** Determine the number of rays $\mathcal{N}_k$ for patch $P_k$ using the threshold $W_{min}$:
    $$\mathcal{N}_k = \begin{cases} 1 & \text{if } W(P_k) < W_{min} \\ \lfloor W(P_k) \times \mathcal{N}_r \rfloor & \text{otherwise} \end{cases}$$
    where $\mathcal{N}_r = K \times \mathcal{N}_p$ is the assumed total number of rays [S1]. The floor operation converts the continuous weight product to an integer ray count [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_patch_entropy_rays(image: np.ndarray, patch_size: int = 16, 
                               max_color_val: int = 255, n_p: float = 1.0, 
                               w_min: float = 0.001) -> list[int]:
    """
    Compute the number of rays to emit per patch based on image entropy.
    
    Args:
        image: numpy array of shape (H, W, 3), with masked pixels set to (96, 96, 96).
        patch_size: int, size of the square patch l.
        max_color_val: int, maximum color value M.
        n_p: float, assumed averaged number of rays per patch.
        w_min: float, minimum weight threshold.
        
    Returns:
        rays_per_patch: list of ints, number of rays for each patch.
    """
    H, W, C = image.shape
    l = patch_size
    patches_per_side = W // l
    K = (H * W) // (l * l)
    
    entropies = np.zeros(K)
    
    for k in range(K):
        row = k // patches_per_side
        col = k % patches_per_side
        
        y_start, y_end = row * l, (row + 1) * l
        x_start, x_end = col * l, (col + 1) * l
        
        patch = image[y_start:y_end, x_start:x_end, :]
        patch_entropy = 0.0
        
        for j in range(C):
            channel_data = patch[:, :, j].flatten()
            num_pixels = len(channel_data)
            
            counts = np.bincount(channel_data, minlength=max_color_val + 1)
            frequencies = counts / num_pixels
            
            valid_freqs = frequencies[frequencies > 0]
            channel_entropy = -np.sum(valid_freqs * np.log(valid_freqs))
            
            patch_entropy += channel_entropy
            
        entropies[k] = patch_entropy
        
    total_entropy = np.sum(entropies)
    
    if total_entropy == 0:
        return [1] * K
        
    weights = entropies / total_entropy
    N_r = K * n_p
    
    rays_per_patch = []
    for w in weights:
        if w < w_min:
            rays_per_patch.append(1)
        else:
            rays_per_patch.append(int(w * N_r))
            
    return rays_per_patch
```

**Edge Cases and Pitfalls**
*   **Zero Entropy:** If all pixels in a patch are identical, the entropy is $0$ [S1]. The weight $W(P_k)$ becomes $0$, and if $W_{min} > 0$, the condition $W(P_k) < W_{min}$ triggers, assigning $1$ ray [S1].
*   **Masked Regions:** Masked pixels are replaced with $(96, 96, 96)$ [S1]. This uniform value lowers patch entropy, potentially reducing ray allocation to masked areas unless $W_{min}$ enforces a minimum [S1].
*   **Division by Zero:** If all patches have zero entropy, the denominator in weight normalization is $0$ [G]. The implementation returns $1$ ray per patch, consistent with the threshold rule [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Reduces computational waste on smooth, uninformative regions and focuses resources on textured areas, improving reconstruction quality for masked regions [S1].
*   **Limitations:** Requires a preprocessing step to compute patch entropy [S1]. Performance depends on the choice of $l$, $M$, $\mathcal{N}_p$, and $W_{min}$ [S1].

## Background
Patch-Based Entropy for Ray Emitting (PERE) was introduced in the context of NeRF-MIR (Neural Radiance Fields for Masked Image Restoration) [S1]. The method leverages image entropy, a concept from information theory, to quantify the richness of detailed information within image patches [S1]. It is used to guide the ray emission scheme in the training loop, ensuring that patches with intricate textures are sampled more frequently [S1].

## Sources
[S1] NeRF-MIR: Toward High-Quality Restoration of Masked Images With Neural Radiance Fields., https://doi.org/10.1109/tnnls.2026.3651302, fetched 2026-10-27
