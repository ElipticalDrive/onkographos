# View-adaptive Group Initialization Strategy

Also called: Group Initialization Strategy

## Overview
The View-adaptive Group Initialization Strategy constructs initial image pairs for dense-view scenes to estimate global camera poses and point clouds for 3D Gaussian Splatting [S1]. It avoids the memory overhead of complete-graph or Swin-based pairing methods by grouping images based on view similarity [S1]. It sets itself apart by computing a difference-rate array to detect similarity breaks, forming local groups where one reference view is paired with others, thereby reducing pairwise DUSt3R inferences [S1].

## How it works
The method initializes the 3D Gaussian Splatting scene by generating a global point cloud and camera poses from a sequence of input images [S1]. It relies on the DUSt3R model [S1] as a prior for estimating pairwise pointmaps.

### Inputs and Outputs
**Inputs:**
- A sequence of $n$ images $I = \{I_1, I_2, \dots, I_n\}$ [S1].
- A pretrained DUSt3R model [S1].

**Outputs:**
- A global point cloud $\hat{J}$ [S1].
- Global camera poses $P$ [S1].
- Scale factors $\sigma$ for each pair [S1].

### Data Structures
- **Image Sequence:** $I$, an ordered list of $n$ images [S1].
- **Similarity Array:** $\text{sim}$, storing cosine similarities between adjacent images [S1].
- **Difference Rate Array:** $\Delta$, storing the absolute difference in similarity between adjacent similarity values [S1].
- **Groups:** $G$, a set of subsequences. Each group $G_p$ has a reference view at index 0 [S1].
- **Image Pairs:** $E$, a set of tuples $(i, j)$ representing the reference view $i$ and a non-reference view $j$ within a group [S1].
- **Pointmaps:** $X_{n,n}, X_{m,n}$, 3D pointmaps estimated by DUSt3R for each image in a pair [S1].
- **Confidence Maps:** $C_{n,n}, C_{m,n}$, per-pixel confidence scores associated with the pointmaps [S1].

### Steps

1. **Compute Adjacent Similarity:**
   Calculate the cosine similarity between each pair of adjacent images in the sequence [S1]. For $i = 1, \dots, n-1$:
   $$ \text{sim}(I_i, I_{i+1}) = \frac{I_i \cdot I_{i+1}}{\|I_i\| \|I_{i+1}\|} $$
   where $I_i \cdot I_{i+1}$ is the dot product and $\|I_i\|$ is the norm of image $I_i$ [S1].

2. **Calculate Difference Rate:**
   Construct the difference rate array $\Delta$ to identify breaks in view similarity [S1]. For $i = 1, \dots, n-2$:
   $$ \Delta_i = |\text{sim}(I_i, I_{i+1}) - \text{sim}(I_{i+1}, I_{i+2})| $$
   where $\Delta_i$ represents the difference in similarity between adjacent image pairs [S1].

3. **Form Groups:**
   Split the image sequence into multiple subsequences (groups) $G_p$ based on the difference rate $\Delta$ [S1]. Within each group $G_p$, the view with index 0 is designated as the reference view [S1].

4. **Construct Image Pairs:**
   Generate the set of image pairs $E$. For each group $G_p$ (where $p \in [0, k]$) and each non-reference view $q$ (where $q \in [1, t]$) in that group, create a pair $e = (i, j)$ where $i = G_p^0$ (the reference view) and $j = G_p^q$ (a non-reference view) [S1].

5. **Estimate Pairwise Pointmaps:**
   Input all pairs $e \in E$ into the pretrained DUSt3R model to obtain the pairwise pointmaps $X_{n,n}, X_{m,n}$ and associated confidence maps $C_{n,n}, C_{m,n}$ for each image in the pair [S1].

6. **Global Optimization:**
   Perform global optimization to align the pointmaps and estimate camera poses [S1]. Minimize the following objective function to obtain $\hat{J}^*$, $P$, and $\sigma$:
   $$ \hat{J}^* = \arg \min_{\hat{J}, P, \sigma} \sum_{e \in E} \sum_{v \in e} \sum_{i=1}^{HW} C_i^{v,e} \|\hat{J}_i^v - \sigma_e P_e X_i^{v,e}\| $$
   where $\hat{J}_i^v$ is the $i$-th point in the global point cloud corresponding to view $v$ in pair $e$ [S1], $P_e$ is the camera pose for pair $e$ [S1], $\sigma_e$ is the scale factor for pair $e$ [S1], $X_i^{v,e}$ is the $i$-th point in the pointmap of view $v$ in pair $e$ [S1], and $C_i^{v,e}$ is the confidence score for that point [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def view_adaptive_group_initialization(images, dust3r_model):
    """
    images: List of N images [I_1, ..., I_N]
    dust3r_model: Pretrained DUSt3R model
    Returns: Global point cloud J, Camera poses P, Scale factors sigma
    """
    n = len(images)
    
    # Step 1: Compute adjacent similarities
    sim = []
    for i in range(n - 1):
        vec_i = images[i].flatten()
        vec_next = images[i+1].flatten()
        dot_product = sum(a * b for a, b in zip(vec_i, vec_next))
        norm_i = (sum(a * a for a in vec_i)) ** 0.5
        norm_next = (sum(a * a for a in vec_next)) ** 0.5
        s = dot_product / (norm_i * norm_next) if norm_i > 0 and norm_next > 0 else 0.0
        sim.append(s)
        
    # Step 2: Calculate difference rate array Delta
    delta = []
    for i in range(n - 2):
        delta.append(abs(sim[i] - sim[i+1]))
        
    # Step 3 & 4: Form groups and construct pairs
    # The source does not specify the threshold or exact algorithm for 
    # splitting the sequence into groups based on the delta array [S1].
    # Implementers must define a threshold or clustering method [G].
    groups = [] # Not given in the sources.
    
    pairs = []
    for group in groups:
        if len(group) == 0:
            continue
        ref_idx = group[0]
        for other_idx in group[1:]:
            pairs.append((ref_idx, other_idx))
            
    # Step 5: Estimate pairwise pointmaps
    pointmaps = {}
    for (i, j) in pairs:
        # DUSt3R inference: generates pairwise pointmaps X and confidence maps C for each image in the pair [S1]
        # The source does not specify the exact API or internal implementation [S1].
        X_i, X_j, C_i, C_j = None, None, None, None # Placeholder for DUSt3R output [G]
        pointmaps[(i, j)] = (X_i, X_j, C_i, C_j)
        
    # Step 6: Global Optimization
    # Minimize: sum_{e in E} sum_{v in e} sum_{i=1}^{HW} C_i^{v,e} || J_i^v - sigma_e P_e X_i^{v,e} ||
    # The source does not specify the optimizer or initialization procedure [S1].
    J_opt, P_opt, sigma_opt = None, None, None # Not given in the sources.
    
    return J_opt, P_opt, sigma_opt
```

### Parameters
- **DUSt3R Model:** A Transformer-based pretrained model used for generating point clouds from image pairs [S1].
- **Threshold for Group Splitting:** Not given in the sources. The method calculates a difference rate array to identify breaks in similarity, but no specific threshold value or adaptive mechanism is described [S1].

### Edge Cases and Pitfalls
- **Zero Norm Images:** If an image has a zero norm (e.g., all black), the cosine similarity calculation involves division by zero [G].
- **Group Splitting Ambiguity:** The exact method for converting the $\Delta$ array into groups is not specified [G].
- **Memory Overhead:** While this method reduces memory compared to complete graphs, dense scenes with many images may still require significant memory for storing pointmaps and performing global optimization [S1].

## Operating characteristics
- **Time Complexity:** Depends on the number of image pairs $|E|$ and the cost of DUSt3R inference [S1]. $|E|$ is significantly less than $O(n^2)$ (complete graph) or $O(n \log n)$ (Swin) for dense views, as it is limited to intra-group pairs [S1]. Global optimization cost depends on the number of points and pairs [S1].
- **Memory Complexity:** Lower than complete-graph methods [S1]. The source reports memory usage of 35118MB for their method vs OOM (Out of Memory) for complete and Swin methods on their test set [S1].
- **Performance:** Achieves high PSNR (30.22) on the reported dataset, comparable to or better than reference methods (Oneref: 29.80 PSNR) while avoiding OOM errors [S1].
- **Strengths:** Scalable to dense-view scenes; avoids memory overflow; leverages strong priors from DUSt3R [S1].
- **Limitations:** Requires a pretrained DUSt3R model; relies on the quality of the grouping strategy; global optimization can be computationally intensive [S1].

## Background
The View-adaptive Group Initialization Strategy was introduced in the paper "EasySplat: View-Adaptive Learning makes 3D Gaussian Splatting Easy" [S1]. It was developed to address the limitations of Structure-from-Motion (SfM) methods and the high memory costs of existing initialization strategies like InstantSplat's complete-graph and Swin-based approaches in dense-view scenarios [S1]. The method utilizes DUSt3R as a powerful prior for pairwise pointmap estimation [S1].

## Sources
[S1] EasySplat: View-Adaptive Learning makes 3D Gaussian Splatting Easy, https://doi.org/10.1109/icme59968.2025.11209122, fetched 2026-10-29
