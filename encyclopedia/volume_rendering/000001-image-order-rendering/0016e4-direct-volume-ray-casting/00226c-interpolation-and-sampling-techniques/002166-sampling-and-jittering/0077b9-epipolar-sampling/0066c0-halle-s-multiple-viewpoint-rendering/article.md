# Halle’s Multiple Viewpoint Rendering

Also called: Epipolar Plane Image (EPI) based Multi-View Rendering, Perspective Shift Rendering

## Overview
Halle’s Multiple Viewpoint Rendering generates perspective-shifted images by exploiting the geometric structure of epipolar plane images (EPIs) [S2]. It solves the problem of efficient multi-view synthesis by extracting horizontal lines from reconstructed $(x, u)$-epipolar images and reassembling them into novel views [S1, unofficial]. Unlike brute-force multiview rendering, its complexity is an order of magnitude lower, though it cannot be applied to existing applications in a non-immersive way [S2]. The method builds on [Epipolar Sampling](3899-epipolar-sampling.md).

## How it works
**Inputs and Outputs**
*   **Input:** A set of reconstructed $(x, u)$-epipolar images, one for each vertical coordinate $y$, typically derived from a focal stack [S1, unofficial].
*   **Output:** A series of novel all-in-focus images representing specific perspective shifts [S1, unofficial].

**Data Structures**
The core data structure is the $(x, u)$-epipolar image for a fixed vertical coordinate $y$ [S1, unofficial]. It is a 2D array where the horizontal axis represents the spatial coordinate $x$ and the vertical axis represents the view coordinate $u$ [G]. Its dimensions are the spatial width $W$ and the number of views $H_u$ [G]. Each element stores the intensity $I(x, u, y)$ [G].

**Steps**
1. Construct the $(x, u)$-epipolar image for each vertical coordinate $y$ in the scene [S1, unofficial].
2. Determine a reference horizontal line corresponding to a fixed view coordinate $u_0$ on the epipolar plane [S1, unofficial].
3. Extract this horizontal line from each $(x, u)$-epipolar image [S1, unofficial].
4. Pile up the extracted horizontal lines to obtain a novel all-in-focus image representing a specific perspective [S1, unofficial].
5. Vary the $u_0$ value of the reference horizontal lines to yield a series of images rendered from different perspectives [S1, unofficial].

**Formulas**
The intensity of the rendered pixel at spatial location $(x, y)$ for a given perspective $u_0$ is:
$$ I_{\text{out}}(x, y) = I_{\text{EPI}}(x, u_0, y) $$
Where:
*   $I_{\text{out}}$ is the output image intensity [S1, unofficial].
*   $I_{\text{EPI}}$ is the intensity in the epipolar plane image [S1, unofficial].
*   $u_0$ is the fixed view coordinate defining the perspective shift [S1, unofficial].

**Parameters**
*   $u_0$: The view coordinate index that determines the viewing angle [S1, unofficial].
*   Typical values: Not given in the sources [S1, unofficial][S2].

**Edge Cases and Pitfalls**
*   **Depth Range Violation:** If the focal stack's depth range is smaller than the object's depth range, blurring and transparency artifacts occur [S1, unofficial].
*   **Boundary Artifacts:** Regions near object boundaries may become transparent due to violations of the in-focus depth range assumption [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def halle_multiple_viewpoint_rendering(epipolar_images, u_0):
    """
    Render a single perspective-shifted image from a set of EPIs.
    
    Args:
        epipolar_images: List of 2D arrays, one per y-slice.
                         Each array has shape (X, U) where X is spatial width
                         and U is the number of views. epipolar_images[y][x][u]
                         is the intensity at x, u, y.
        u_0: Integer view coordinate defining the perspective.
        
    Returns:
        rendered_image: 2D list of shape (Y, X) representing the novel view.
    """
    if not epipolar_images:
        return []
        
    Y = len(epipolar_images)
    X = len(epipolar_images[0])
    U = len(epipolar_images[0][0])
    
    if u_0 < 0 or u_0 >= U:
        raise ValueError("u_0 is out of bounds for the epipolar images.")
        
    rendered_image = [[0.0] * X for _ in range(Y)]
    
    # Steps 3 & 4: Extract horizontal lines at u_0 and pile them up
    for y in range(Y):
        for x in range(X):
            rendered_image[y][x] = epipolar_images[y][x][u_0]
            
    return rendered_image

def render_perspective_series(epipolar_images, u_values):
    """
    Render a series of images for different perspectives.
    
    Args:
        epipolar_images: List of 2D arrays [y][x][u].
        u_values: List of integer view coordinates to render.
        
    Returns:
        series: List of rendered 2D images.
    """
    series = []
    for u_0 in u_values:
        img = halle_multiple_viewpoint_rendering(epipolar_images, u_0)
        series.append(img)
    return series
```

## Operating characteristics
*   **Time Complexity:** An order of magnitude lower than brute-force multiview rendering [S2]. The extraction and stacking operation is linear with respect to the output pixel count [G].
*   **Memory Complexity:** Requires storage for the EPIs [G]. The size depends on the number of views and spatial resolution [G].
*   **Strengths:** Exploits the geometric structure of EPIs to render scenes from several views simultaneously [S2].
*   **Limitations:** Cannot be applied with existing applications in a non-immersive way [S2]. Blurring and transparency artifacts occur if the focal stack's depth range is smaller than the object's depth range [S1, unofficial].
*   **When to use:** Not given in the sources [S1, unofficial][S2].
*   **When not to use:** Not given in the sources [S1, unofficial][S2].

## Background
Halle’s Multiple Viewpoint Rendering was introduced by M. Halle in the SIGGRAPH 98 Proceedings [S2]. It is based on the geometric properties of epipolar plane images (EPIs) [S2]. The method is cited in the context of light field reconstruction and multi-view display systems [S1, unofficial][S2].

## Sources
[S1] Partial light field tomographic reconstruction from a fixed-camera focal stack, https://arxiv.org/abs/1503.01903v1, fetched 2026-10-26 (unofficial)
[S2] Distributed rendering for multiview parallax displays, https://doi.org/10.1117/12.650171, fetched 2026-11-01
