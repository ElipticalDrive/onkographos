# Salient 3D Landmark Selection

Also called: Landmark Selection for Visual Localization

## Overview
Salient 3D Landmark Selection is a greedy search algorithm designed to select a subset of $N$ effective and non-redundant 3D landmarks from a set of Gaussian primitives for visual localization [S1]. It addresses the problem of computational redundancy in 3D Gaussian Splatting (3DGS) maps, where a large number of primitives (e.g., ~400k for indoor scenes) contain information unnecessary for pose estimation, incurring high costs on mobile or lightweight devices [S1]. It sets itself apart from sibling methods like [CG-SLAM](9196-cg-slam.md) and [iMAP](11979-imap.md) by operating directly on the differentiable Gaussian primitives of a 3DGS scene, using a composite saliency score to ensure even scene coverage, rather than relying on traditional feature point extraction or semantic segmentation [S1].

## How it works
**Inputs:**
*   $P$: The set of all Gaussian primitives in the scene [S1]. Each primitive $p$ has a position $\mu$, a learnable landmark probability score $a$, a set of viewing directions $\{o_i\}$ from which it was observed during reconstruction, and a set of distances $\{d_i\}$ to corresponding surface points [S1].
*   $N$: The target number of selected 3D landmarks [S1].
*   $r$: The initial search radius for spatial separation [S1].
*   $tr$: Distance error threshold parameter for the Generalizability term [S1].

**Outputs:**
*   $S$: The set of selected landmark primitives, where $|S| = N$ [S1].

**Data Structures:**
*   $P$: List of primitives [S1].
*   $S$: List of selected primitives [S1].
*   $\Omega$: Candidate set of primitives satisfying spatial constraints [S1].

**Formulas:**
The saliency score $H(p)$ for a primitive $p$ is computed as [S1]:
$$ H(p) = 2 \cdot \text{Sig}(p) + \min(2, \text{Gen}(p)) + \text{Geo}(p) $$

1.  **Significance ($\text{Sig}(p)$):** Evaluated using the learnable landmark probability score $a$ assigned to each primitive during the optimization process [S1]:
    $$ \text{Sig}(p) = a $$

2.  **Generalizability ($\text{Gen}(p)$):** Evaluated using the largest angle between any two viewing directions from the database images, adjusted by distance error consistency [S1]. Let $O$ be the set of camera centers $\{o_i\}$ of the database images, and $\mu$ be the location of primitive $p$ [S1]. Let $d_i$ be the distance from the primitive to the surface point observed by the $i$-th camera [S1]. The term is defined as [S1]:
    $$ \text{Gen}(p) = \max_{o_i, o_j \in O} \arccos\left( \frac{(o_i - \mu) \cdot (o_j - \mu)}{\|o_i - \mu\| \|o_j - \mu\|} \right) + \min\left(2, \frac{tr}{\text{Std}(\{d_i\})}\right) $$
    *Note: The source text presents the formula with fragmented notation [S1].*

3.  **Geometry Consistency ($\text{Geo}(p)$):** Measures multi-view geometric error using multiview 3D distance error, where primitives with smaller errors and alignment to the scene surface are more reliable [S1]. The exact closed-form expression is fragmented in the source text (`Geo(p) = min(2, ...`) [S1].

**Algorithm Steps:**
1.  **Compute Saliency:** For every primitive $p \in P$, calculate $H(p)$ using the formulas above [S1].
2.  **Initialize:** Set the selected set $S = \emptyset$ [S1].
3.  **Select First Landmark:** Find the primitive $p_{max}$ with the highest $H(p)$ in $P$ and add it to $S$ [S1].
4.  **Greedy Search:** While $|S| < N$:
    a.  Define candidate set $\Omega = \{ p \in P \mid \| \mu_p - \mu_s \| > r, \forall s \in S \}$, where $\mu_p$ and $\mu_s$ are the positions of primitive $p$ and landmark $s$ respectively [S1].
    b.  Find $p_{cand} = \arg \max_{p \in \Omega} H(p)$ [S1].
    c.  If $\Omega$ is not empty: add $p_{cand}$ to $S$ [S1].
    d.  If $\Omega$ is empty: reduce the search radius $r = r / 2$ and repeat step 4a [S1].
5.  **Return:** Output $S$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def salient_3d_landmark_selection(P, N, r_initial, tr):
    """
    P: List of primitives, each with attributes:
       - pos: 3D position vector
       - a: landmark probability score
       - views: list of camera center vectors observed
       - dists: list of distances to surface points
    N: Target number of landmarks
    r_initial: Initial search radius
    tr: Distance error threshold
    """
    S = []
    scores = {}
    
    # Step 1: Compute saliency scores for all primitives
    for p in P:
        sig = p.a
        
        # Generalizability: max viewing angle + distance consistency term
        max_angle = 0.0
        views = p.views
        for i in range(len(views)):
            for j in range(i + 1, len(views)):
                v1 = views[i] - p.pos
                v2 = views[j] - p.pos
                n1 = norm(v1)
                n2 = norm(v2)
                if n1 > 0 and n2 > 0:
                    cos_a = dot(v1, v2) / (n1 * n2)
                    cos_a = max(-1.0, min(1.0, cos_a))
                    angle = acos(cos_a)
                    if angle > max_angle:
                        max_angle = angle
                        
        dists = p.dists
        if len(dists) > 1:
            m = mean(dists)
            var = sum((d - m)**2 for d in dists) / len(dists)
            std_d = sqrt(var)
            dist_term = tr / std_d if std_d > 0 else 2.0
        else:
            dist_term = 0.0
            
        gen = max_angle + min(2.0, dist_term)
        
        # Geometry Consistency: exact formula is fragmented in source [S1]
        # Placeholder implementation for runnable code
        geo = 0.0 
        
        h_p = 2.0 * sig + min(2.0, gen) + geo
        scores[p] = h_p

    # Step 2: Select initial landmark (highest score)
    if not P:
        return S
        
    p_best = max(P, key=lambda x: scores[x])
    S.append(p_best)
    
    # Step 3: Greedy search
    r = r_initial
    while len(S) < N:
        candidates = []
        for p in P:
            if p in S:
                continue
            is_valid = True
            for s in S:
                if norm(p.pos - s.pos) <= r:
                    is_valid = False
                    break
            if is_valid:
                candidates.append(p)
        
        if candidates:
            p_next = max(candidates, key=lambda x: scores[x])
            S.append(p_next)
        else:
            r = r / 2.0
            # Source states to reduce radius and repeat search [S1].
            # No explicit termination condition at r=0 is provided [S1].

    return S

def norm(v):
    return sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def mean(lst):
    return sum(lst) / len(lst)
```

**Parameters:**
*   $N$: Target number of selected 3D landmarks [S1].
*   $r$: Initial search radius. Not given in the sources. [S1]
*   $tr$: Distance error threshold parameter. Not given in the sources. [S1]

**Edge Cases and Pitfalls:**
*   **Empty Candidate Set:** If no primitives are found outside radius $r$, $r$ is halved and the search repeats [S1]. The source does not specify behavior if $r$ reaches zero without finding candidates [S1].
*   **Geometry Consistency Formula:** The exact formula for $\text{Geo}(p)$ is fragmented in the source text, only referenced as Equation (13) and described as multiview 3D distance error [S1].
*   **Generalizability Calculation:** The source text for $\text{Gen}(p)$ is fragmented, requiring standard interpretation of viewing angle diversity plus a distance consistency term [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1]
*   **Memory Complexity:** Not given in the sources. [S1]
*   **Strengths:** Reduces computational cost for visual localization on mobile or lightweight devices by filtering redundant primitives [S1]. Ensures even scene coverage [S1].
*   **Limitations:** Relies on the quality of the initial Gaussian primitive reconstruction and the learnable probability score $a$ [S1]. The exact geometry consistency metric is not fully specified [S1].
*   **When to use:** When performing visual localization on 3DGS maps with limited computational resources [S1].
*   **When not to use:** Not given in the sources. [S1]

## Background
The method was introduced in the paper "SplatLoc: 3D Gaussian Splatting-based Visual Localization for Augmented Reality" [S1]. It addresses the issue that 3DGS produces a large number of primitives (e.g., 400k for indoor scenes) which contain redundant information for localization [S1]. Previous works reduced map points via differentiable optimization or importance, but lacked a clear standard for distinctiveness [S1]. This method proposes a saliency-based greedy search to select a subset of Gaussian primitives for efficient and robust pose estimation [S1].

## Sources
[S1] SplatLoc: 3D Gaussian Splatting-based Visual Localization for Augmented Reality., https://doi.org/10.1109/tvcg.2025.3549563, fetched 2026-10-26
