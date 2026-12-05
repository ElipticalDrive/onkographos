# NeRF-In Inpainting Optimization

Also called: Free-Form NeRF Inpainting with RGB-D Priors, NeRF object removal

## Overview
NeRF-In is a framework for removing unwanted objects or retouching undesired regions in a 3D scene represented by a pre-trained Neural Radiance Field (NeRF) without requiring category-specific training data or additional training procedures [S1, unofficial]. It solves the problem of intuitive 3D editing by optimizing the NeRF parameters $\Theta$ based on user-provided masks and RGB-D priors derived from 2D images [S1, unofficial]. Unlike methods that rely on separate inpainting per view which causes visual inconsistencies, NeRF-In jointly inpaints content across multiple views by updating the NeRF model's parameters, leveraging the implicit view consistency of the neural network [S1, unofficial]. It sets itself apart from siblings like [Adaptive View Selection for Inpainting](12405-adaptive-view-selection-for-inpainting.md) and [Reference-guided Controllable Inpainting of NeRFs](13952-reference-guided-controllable-inpainting-of-nerfs.md) by its specific use of joint color and depth guidance losses derived from a single user-drawn mask and transferred segmentation, rather than reference images or adaptive view weighting [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A pre-trained NeRF model $F_\Theta$, a user-chosen camera position $o_u$, a rendered view $I_u = F_{\Theta_{image}}(o_u)$, and a user-drawn free-form mask $M_u$ on $I_u$ where $M_u=1$ for pixels outside the masked region (background/valid) and $M_u=0$ inside the region to be removed [S1, unofficial].
*   **Output:** An updated NeRF model with parameters $\tilde{\Theta}$ that removes the unwanted object in the masked region across all rendered views [S1, unofficial].

**Data Structures:**
*   **Camera Trajectory:** A set of $K$ camera positions $O = \{o_s \mid s = 1 \dots K\}$ sampled along a pre-set trajectory (e.g., LLFF test-set trajectory) [S1, unofficial].
*   **Masks:** Transferred masks $M = \{M_s \mid s = 1 \dots K\}$ generated for each sampled view $o_s$ [S1, unofficial].
*   **Guidance Materials:**
    *   Guiding color images $I^G = \{I_s^G \mid s = 1 \dots K\}$, where $I_u^G$ is the inpainted user view and $I_s^G$ for $s \neq u$ are inpainted sampled views [S1, unofficial].
    *   Guiding depth images $D^G = \{D_s^G \mid s = 1 \dots K\}$ [S1, unofficial].
*   **NeRF Model:** A multi-layer perceptron $F_\Theta$ mapping $(\mathbf{x}, \mathbf{d}) \to (\sigma, \mathbf{c})$, with coarse and fine sampling stages [S1, unofficial].

**Numbered Steps:**
1.  **Mask Transfer:** Transfer the user-drawn mask $M_u$ from the user-chosen view $I_u$ to the sampled views $O$ to generate transferred masks $M = \{M_s\}$ using a video object segmentation method (e.g., STCN) [S1, unofficial].
2.  **Guiding Material Generation:**
    *   Generate guiding color images $I_s^G$ for each sampled view $o_s$ using a single image inpainting method $\rho$: $I_s^G = \rho(I_s, M_s)$ [S1, unofficial].
    *   Generate guiding depth images $D_s^G$ using a depth completion method $\tau$: $D_s^G = \tau(D_s, M_s, I_s^G)$, where $D_s$ is the rendered depth from the pre-trained NeRF [S1, unofficial].
3.  **View Selection:** Define the set of all views $O_{all}$ and outside views $O_{out}$. In the main framework, set $O_{all} = \{o_u\}$ (only the user-chosen view) and $O_{out} = O$ (all sampled views including $o_u$) [S1, unofficial]. This choice prevents visual inconsistency introduced by using multiple inpainted images as color guidance [S1, unofficial].
4.  **Optimization:** Optimize the NeRF parameters $\Theta$ to obtain $\tilde{\Theta}$ by minimizing the joint inpainting formulation $\Phi(M_u, I_u^G, M, D_s^G)$, which consists of a color-guiding loss $L_{color}(\Theta)$ and a depth-guiding loss $L_{depth}(\Theta)$ [S1, unofficial].

**Formulas:**
The expected color $\hat{C}(\mathbf{r})$ of a camera ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ is computed via volume rendering integral [S1, unofficial]:
$$
\hat{C}(\mathbf{r}) = \sum_{i=1}^{N} T(t_i)(1 - \exp(-\sigma(t_i)\delta_i))c(t_i)
$$
where $T(t_i) = \exp(-\sum_{j=1}^{i-1} \sigma(t_j)\delta_j)$, $N$ is the number of quadrature points, $\delta_i = t_{i+1} - t_i$, and $c(t_i), \sigma(t_i)$ are color and density at point $t_i$ produced by $F_\Theta$ [S1, unofficial].

The total color-guiding loss $L_{color}(\Theta)$ is the sum of the all-view color loss $L_{all\_color}(\Theta)$ and the outside-view color loss $L_{out\_color}(\Theta)$ [S1, unofficial]:
$$
L_{color}(\Theta) = L_{all\_color}(\Theta) + L_{out\_color}(\Theta)
$$
where [S1, unofficial]:
$$
L_{all\_color}(\Theta) = \sum_{o \in O_{all}} \| F_{\Theta_{image}}(o) - I_o^G \|_2^2
$$
$$
L_{out\_color}(\Theta) = \sum_{o \in O_{out}} \| F_{\Theta_{image}}(o) - I_o^G \|_2^2 M_o
$$
Here, $F_{\Theta_{image}}: o \to I$ is the function that renders an image from camera position $o$ [S1, unofficial].

The depth-guiding loss $L_{depth}(\Theta)$ measures the L2 distance between rendered fine/coarse depth images and guiding depth $D_G(o_s)$ for sampled camera positions $o_s$ [S1, unofficial]:
$$
L_{depth}(\Theta) = \sum_{o_s \in O} \left( \| D_f(o_s) - D_G(o_s) \|_2^2 + \| D_c(o_s) - D_G(o_s) \|_2^2 \right)
$$
where $D_f(o_s)$ is the fine volume predicted depth image and $D_c(o_s)$ is the coarse volume predicted depth image, computed by accumulating density $\sigma$ from ray batches [S1, unofficial].

The total loss to minimize is [S1, unofficial]:
$$
\tilde{\Theta} := \arg \min_{\Theta} L_{color}(\Theta) + L_{depth}(\Theta)
$$

**Parameters:**
*   $K$: Number of sampled camera positions/views used for inpainting guidance [S1, unofficial].
*   Batch size: 4,096 [S1, unofficial].
*   Number of sample points in fine model: 128 [S1, unofficial].
*   Number of sample points in coarse model: 64 [S1, unofficial].
*   Optimizer: Adam [S1, unofficial].
*   Optimization steps: 50,000 steps [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim

def nerf_in_optimization(nerf_model, user_view_idx, user_mask, sampled_views, 
                         video_seg_model, image_inpaint_model, depth_completion_model, 
                         num_steps, lr):
    """
    Optimizes a pre-trained NeRF to remove an object specified by a user mask.
    
    Args:
        nerf_model: Pre-trained NeRF model F_Theta.
        user_view_idx: Index of the user-chosen view o_u.
        user_mask: Binary mask M_u for the user-chosen view (1 for valid, 0 for object).
        sampled_views: List of camera positions O = {o_s}.
        video_seg_model: Video object segmentation model (e.g., STCN).
        image_inpaint_model: Image inpainting model (e.g., MST).
        depth_completion_model: Depth completion model (e.g., Fast Bilateral Solver).
        num_steps: Number of optimization steps (50,000).
        lr: Learning rate for Adam optimizer.
        
    Returns:
        Updated NeRF model parameters.
    """
    # 1. Mask Transfer
    # Render initial views to get base images for segmentation
    initial_images = []
    for view in sampled_views:
        # Render RGB image from NeRF
        img = nerf_model.render_image(view)
        initial_images.append(img)
        
    # Transfer user mask to all sampled views using video segmentation
    # M_s = STCN(I_u, M_u, I_s)
    transferred_masks = video_seg_model.transfer(user_mask, initial_images[user_view_idx], initial_images)
    
    # 2. Guiding Material Generation
    guiding_colors = []
    guiding_depths = []
    
    for i, view in enumerate(sampled_views):
        # Generate guiding color: I_s^G = rho(I_s, M_s)
        # Note: For user view, I_u^G is inpainted I_u with M_u
        if i == user_view_idx:
            inpainted_color = image_inpaint_model.inpaint(initial_images[user_view_idx], user_mask)
        else:
            inpainted_color = image_inpaint_model.inpaint(initial_images[i], transferred_masks[i])
        guiding_colors.append(inpainted_color)
        
        # Generate guiding depth: D_s^G = tau(D_s, M_s, I_s^G)
        # Render initial depth D_s from NeRF
        initial_depth = nerf_model.render_depth(view)
        guiding_depth = depth_completion_model.complete(initial_depth, transferred_masks[i], inpainted_color)
        guiding_depths.append(guiding_depth)
        
    # 3. View Selection
    # O_all = {o_u}, O_out = O (all sampled views)
    o_u = sampled_views[user_view_idx]
    O_all = [o_u]
    O_out = sampled_views
    
    # 4. Optimization Loop
    optimizer = optim.Adam(nerf_model.parameters(), lr=lr)
    
    for step in range(num_steps):
        optimizer.zero_grad()
        
        total_loss = 0.0
        
        # L_all_color: Compare rendered user view with inpainted user view
        # L_all_color = || F(o_u) - I_u^G ||^2
        rendered_user = nerf_model.render_image(o_u)
        loss_all_color = torch.mean((rendered_user - guiding_colors[user_view_idx])**2)
        total_loss += loss_all_color
        
        # L_out_color: Compare rendered sampled views with their inpainted guides, masked
        # L_out_color = sum( || F(o_s) - I_s^G ||^2 * M_s )
        loss_out_color = 0.0
        for i, view in enumerate(O_out):
            rendered_view = nerf_model.render_image(view)
            mask = transferred_masks[i]
            # Mask is 1 for valid, 0 for object. We want to match the guide in valid regions?
            # Wait, the formula says L_out_color measures color difference outside the mask.
            # M_o is the transferred mask. M_o=1 outside.
            # So we penalize difference where M_o=1.
            # However, the goal is to remove the object. The guide I_s^G contains the inpainted content.
            # The formula (10) uses M_o. If M_o=1 (outside), we enforce similarity to guide.
            # If M_o=0 (inside), we don't enforce similarity to guide? 
            # Actually, the guide I_s^G has the object removed. So enforcing similarity to guide 
            # in the masked region (M_o=0) would force the NeRF to match the inpainted content.
            # But the formula uses M_o as a multiplier. 
            # Let's re-read: "L_out_color is used to measure the color difference outside the mask".
            # And "O_out = O". 
            # If we only want to preserve outside views, we should enforce L_out_color on O_out.
            # But we also want to inpaint the inside.
            # The paper says: "Our framework obtains stable results for most of the scene using user-chosen view only; 
            # thus, we choose to not to include other inpainted images in the computation of L_all_color."
            # And L_out_color uses M_o.
            # If M_o=0 (object), the term is 0. So L_out_color does NOT constrain the object region in sampled views?
            # This seems to rely on L_depth and L_all_color (on user view) to propagate changes.
            # Let's implement exactly as formula (10).
            diff = (rendered_view - guiding_colors[i])**2
            loss_out_color += torch.mean(diff * mask)
            
        total_loss += loss_out_color
        
        # L_depth: Enforce depth consistency with guiding depth
        # L_depth = sum( || D_f(o_s) - D_G(o_s) ||^2 + || D_c(o_s) - D_G(o_s) ||^2 )
        loss_depth = 0.0
        for view in sampled_views:
            # Render fine and coarse depth
            depth_f = nerf_model.render_depth_fine(view)
            depth_c = nerf_model.render_depth_coarse(view)
            guide_d = guiding_depths[sampled_views.index(view)]
            
            loss_depth += torch.mean((depth_f - guide_d)**2)
            loss_depth += torch.mean((depth_c - guide_d)**2)
            
        total_loss += loss_depth
        
        total_loss.backward()
        optimizer.step()
        
    return nerf_model
```

**Edge Cases and Pitfalls:**
*   Optimizing only with masked MSE (mmse) on the transferred masks without explicit guidance causes the unwanted object to remain in the result [S1, unofficial].
*   Using only depth-guiding loss ($L_{depth}$) introduces color noise outside the masked region and loses color information in flat regions [S1, unofficial].
*   Using multiple inpainted images as color guidance introduces visual inconsistency between views [S1, unofficial].
*   Artifacts in the initial guidance materials (from $\rho$ and $\tau$) may propagate to the optimized NeRF [S1, unofficial].

## Subtopics

### Removing-NeRF
A method that removes objects by optimizing a NeRF using posed RGB-D images with 2D masks and 2D inpainted frames from LaMa [S2]. It employs confidence-based view selection to automatically exclude inconsistent views during optimization [S2].

## Operating characteristics
*   **Time Complexity:** Optimization takes approximately 5 hours for 50,000 steps on a GTX-1080 GPU [S1, unofficial].
*   **Memory Complexity:** Depends on the batch size (4,096 rays) and the number of sample points (64 coarse, 128 fine) [S1, unofficial].
*   **Performance:** Generates visually plausible inpainted results that resemble ground truth results in different views on the LLFF dataset and custom datasets [S1, unofficial].
*   **Strengths:** No category-specific training data or procedure required; maintains view consistency across views; corrects geometry via depth guidance [S1, unofficial].
*   **Limitations:** Relies on the quality of 2D inpainting and depth completion priors; struggles if 2D inpainting results are perceptually inconsistent [S1, unofficial][S2].
*   **When to use:** When removing unwanted objects from a pre-trained NeRF without access to category-specific training data or when view consistency is critical [S1, unofficial].
*   **When not to use:** When the 2D inpainting priors are likely to be inaccurate or inconsistent across views [S1, unofficial][S2].

## Background
NeRF-In was introduced by Hao-Kang Liu, I-Chao Shen, and Bing-Yu Chen in 2022 [S1, unofficial]. It is the first framework to enable users to remove unwanted objects or retouch undesired regions in a 3D scene represented by a pre-trained NeRF without any category-specific data and training [S1, unofficial]. The method builds on the principles of differentiable volume rendering and 2D image inpainting techniques [S1, unofficial]. It is implemented in PyTorch and Python 3.9 [S1, unofficial].

## Sources
[S1] NeRF-In: Free-Form NeRF Inpainting with RGB-D Priors, https://doi.org/10.48550/arxiv.2206.04901, fetched 2026-10-26 (unofficial)
[S2] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
