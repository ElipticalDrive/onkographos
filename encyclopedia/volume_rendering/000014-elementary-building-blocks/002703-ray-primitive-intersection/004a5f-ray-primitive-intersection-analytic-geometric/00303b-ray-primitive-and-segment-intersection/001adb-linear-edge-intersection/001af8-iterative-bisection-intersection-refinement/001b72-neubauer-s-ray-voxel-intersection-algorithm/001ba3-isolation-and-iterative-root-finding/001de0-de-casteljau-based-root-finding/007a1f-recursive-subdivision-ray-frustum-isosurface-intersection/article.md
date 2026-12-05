# Recursive Subdivision Ray-Frustum/Isosurface Intersection

Also called: Hex-Based High-Order Geometry Intersection, NURBS/Bézier Patch Subdivision Intersection, Ray Frustum/Isosurface Intersection via Subdivision and Newton-Raphson, Ray Frustum/Isosurface Silhouette Intersection Detection, Ray frustum/isosurface intersection, Subdivision-based solver for S

## Overview
This method computes the complete set of parameter values $\mathcal{S}$ where a ray frustum intersects an isosurface defined by parametric patches, including both direct intersections (types 1 and 2) and silhouette intersections (type 3) where the ray misses the surface but the silhouette is visible within the pixel frustum [S1]. It distinguishes itself from standard ray tracing by detecting type 3 intersections, which are missed by standard ray-isosurface intersection methods and pixel subdivision sampling approaches [S1]. It builds on [de Casteljau-based root finding](1596-de-casteljau-based-root-finding.md) by using recursive subdivision to isolate roots and Newton-Raphson for refinement, while employing an Oriented Bounding Box (OBB) for efficient culling [S1].

## How it works
**Inputs:**
- Parametric geometry patch $\mathcal{V}_i(\mathbf{u})$ and attribute mapping $\mathcal{A}_i(\mathbf{u})$ in eye space, where $\mathbf{u} = (u_1, u_2, u_3)$ is in the parametric domain.
- Projection matrix $\mathbf{P}$ defining the camera frustum (near, far planes).
- Image resolution $h \times h$ and pixel coordinates $(s, t)$.
- Isovalue $\tilde{a}$.
- Tolerance $\varepsilon = 1/(2h)$.

**Outputs:**
- Set $\mathcal{S} = \mathcal{S}_I \cup \mathcal{S}_S$, where $\mathcal{S}_I$ contains parameters for direct intersections (ray passes through surface) and $\mathcal{S}_S$ contains parameters for silhouette intersections (ray misses surface, but silhouette is visible) [S1].

**Data Structures:**
- Candidate list $L$: A list of tuples $(\mathcal{P}_{i,\ell,k}(\mathbf{u}), \delta_{i,\ell,k}(\mathbf{u}))$ representing subpatches to be processed.
- OBB: Defined by center $\mathcal{P}_{i,\ell,k}(\mathbf{u}_c)$ and normals $\mathbf{v}_1, \mathbf{v}_2, \mathbf{v}_3$. Bounds are determined by projecting control point coefficients onto planes at the center with normals $\pm \mathbf{v}_1, \pm \mathbf{v}_2, \pm \mathbf{v}_3$ [S1].

**Steps:**

1. **Pre-filtering (Optional):** Identify candidate geometry subpatches $(\hat{\mathcal{V}}_i(\mathbf{u}), \hat{\mathcal{A}}_i(\mathbf{u}))$ that potentially intersect the ray frustum or contain the isosurface at isovalue $\tilde{a}$ [S1].

2. **Transform to Perspective Space:**
   Transform control point coefficients $c_i = (x_i, y_i, z_i)$ and weights $w_i$ from eye space to perspective space using $\mathbf{P}$ to obtain $\hat{c}_i$ and $\hat{w}_i$:
   $$
   (\hat{w}_i \hat{x}_i, \hat{w}_i \hat{y}_i, \hat{w}_i \hat{z}_i, \hat{w}_i)^T = \mathbf{P} \circ (w_i x_i, w_i y_i, w_i z_i, w_i)^T
   $$
   Specifically:
   $$
   \hat{x}_i = \frac{near \cdot x_i}{z_i}, \quad \hat{y}_i = -\frac{near \cdot y_i}{z_i}, \quad \hat{z}_i = \frac{2 \cdot far \cdot near + (far+near)z_i}{(far-near)z_i}, \quad \hat{w}_i = -w_i z_i
   $$
   [S1]

3. **Define Pixel Planes:**
   For pixel $(s, t)$, define orthogonal planes in perspective space intersecting at the ray center:
   $$
   x - b_s = 0, \quad y - b_t = 0
   $$
   where $b_k = 2(k/h) - 1 + k/(2h)$ for $k \in \{s, t\}$ [S1].

4. **Construct Rational B-Splines for Intersection ($\mathcal{P}$):**
   Compute:
   $$
   \begin{pmatrix} \hat{\alpha}(\mathbf{u}) \\ \hat{\beta}(\mathbf{u}) \\ \hat{\gamma}(\mathbf{u}) \end{pmatrix} := \frac{1}{\hat{w}(\mathbf{u})} \begin{pmatrix} \hat{x}(\mathbf{u}) \\ \hat{y}(\mathbf{u}) \\ a(\mathbf{u}) \end{pmatrix} - \begin{pmatrix} b_s \\ b_t \\ \tilde{a} \end{pmatrix}
   $$
   where $a(\mathbf{u})$ is the attribute field [S1].
   Construct B-splines $\mathcal{P}_i(\mathbf{u})$ and $\delta_i(\mathbf{u})$:
   $$
   \mathcal{P}_i(\mathbf{u}) := \sum_{j=1}^{d+1} Q_{j+i-1} \mathcal{B}_{i,d,\tau}(\mathbf{u}) = (\alpha_i(\mathbf{u}), \beta_i(\mathbf{u}), \gamma_i(\mathbf{u}))
   $$
   $$
   \delta_i(\mathbf{u}) := \sum_{j=1}^{d+1} \delta_{j+i-1} \mathcal{B}_{i,d,\tau}(\mathbf{u})
   $$
   where $Q_{j+i-1} = (\alpha_{j+i-1}, \beta_{j+i-1}, \gamma_{j+i-1})$ are derived from the transformed coefficients [S1].

5. **Initialize Subdivision:**
   Set initial patch tuple $(\mathcal{P}_{i,1,1}(\mathbf{u}), \delta_{i,1,1}(\mathbf{u})) := (\mathcal{P}_i(\mathbf{u}), \delta_i(\mathbf{u}))$ and initialize candidate list $L = \{(\mathcal{P}_{i,1,1}(\mathbf{u}), \delta_{i,1,1}(\mathbf{u}))\}$ [S1].

6. **Recursive Subdivision Loop:**
   While $L$ is not empty:
   a. Pop a subpatch $(\mathcal{P}_{i,\ell,k}(\mathbf{u}), \delta_{i,\ell,k}(\mathbf{u}))$ from $L$.
   b. **OBB Construction:**
      Let $\mathbf{u}_c$ be the center of the parametric domain. Compute the Jacobian matrix of $\mathcal{P}_{i,\ell,k}(\mathbf{u}_c)$. Select the two directions with the largest magnitudes from the partial derivatives to form the main plane. Set $\mathbf{v}_1$ to the unit vector in the direction of $\partial \mathcal{P}/\partial u_1$, $\mathbf{v}_3$ to the unit vector in the direction of $\partial \mathcal{P}/\partial u_1 \times \partial \mathcal{P}/\partial u_2$, and $\mathbf{v}_2 = \mathbf{v}_3 \times \mathbf{v}_1$ [S1].
   c. **OBB Projection:**
      Project the coefficients $(\alpha_k, \beta_k, \gamma_k)$ defining $\mathcal{P}_{i,\ell,k}(\mathbf{u})$ onto the planes located at position $\mathcal{P}_{i,\ell,k}(\mathbf{u}_c)$ with normals $\mathbf{v}_1, \mathbf{v}_2, \mathbf{v}_3$ and $-\mathbf{v}_1, -\mathbf{v}_2, -\mathbf{v}_3$ to determine the OBB bounds [S1].
   d. **Culling:**
      If the OBB does not contain the origin $\mathbf{0}=(0,0,0)$:
      i. Check for sign changes in the coefficients defining $\gamma_{i,\ell,k}(\mathbf{u})$ or $\delta_{i,\ell,k}(\mathbf{u})$.
      ii. If there is **no** sign change in either set, discard the patch [S1].
      iii. If there is a sign change in **both** sets, compute $\mathbf{u}$ such that $\hat{\mathcal{V}}(\mathbf{u})$ lies on the isosurface silhouette and add $\mathbf{u}$ to $\mathcal{S}_S^S$ (see Silhouette Detection below) [S1].
      iv. If the OBB contains the origin, add the subpatch to $L$ [S1].
   e. **Refinement (if OBB contains origin):**
      i. Use the 3D Normal Cone (NC) test on $\mathcal{Q}_{i,\ell,k}(\mathbf{u}) = (\gamma_{i,\ell,k}(\mathbf{u}), \delta_{i,\ell,k}(\mathbf{u}), \eta_{i,\ell,k}(\mathbf{u}))$.
      ii. If NC test fails (NCs intersect), subdivide $\mathcal{Q}_{i,\ell,k}(\mathbf{u})$ into 8 subpatches and add them to $L$ [S1].
      iii. If NC test succeeds (NCs do not intersect), use Newton's method to find a solution $\mathbf{u}$ and add it to $\mathcal{S}_I^S$ if the intersection condition is satisfied [S1].

7. **Silhouette Detection (Type 3):**
   For patches with sign changes in both $\gamma$ and $\delta$ coefficients:
   a. Compute gradient normal $\nu(\mathbf{u}) := J_{\hat{\mathbf{x}}}(\mathbf{u}) \cdot \nabla_{\mathbf{u}} \mathcal{A}(\mathbf{u})$ [S1].
   b. Compute silhouette components:
      $$
      \hat{\delta}(\mathbf{u}) := \nu(\mathbf{u})_{\hat{z}}
      $$
      $$
      \hat{\eta}(\mathbf{u}) := \left( \begin{pmatrix} \hat{x}(\mathbf{u}) \\ \hat{w}(\mathbf{u}) \end{pmatrix}, \frac{\hat{y}(\mathbf{u})}{\hat{w}(\mathbf{u})}, 0 \right) \times (\nu(\mathbf{u})_x, \nu(\mathbf{u})_y, 0)_{\hat{z}}
      $$
      [S1]
   c. Solve $\mathcal{Q}_{i,\ell,k}(\mathbf{u}) = \mathbf{0}$ using subdivision and NC test. If a solution $\mathbf{u}$ is found, verify the weighted silhouette condition:
      $$
      \begin{pmatrix} |\delta(\mathbf{u})| \\ |\eta(\mathbf{u})| \\ |\gamma(\mathbf{u})| \end{pmatrix} < w(\mathbf{u}) \begin{pmatrix} \varepsilon \\ \varepsilon \\ \varepsilon \end{pmatrix}
      $$
      If satisfied, add $\mathbf{u}$ to $\mathcal{S}_S^S$ [S1].

8. **Filtering:**
   Apply a filtering process to remove extra parameter values in $\mathcal{S}^S = \mathcal{S}_I^S \cup \mathcal{S}_S^S$ that represent the same root to gain the final set $\mathcal{S}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def recursive_subdivision_ray_frustum_intersection(patch, projection_matrix, pixel_s, pixel_t, h, isovalue, epsilon):
    # Step 2: Transform to Perspective Space
    # patch has control points c_i = (x_i, y_i, z_i) and weights w_i
    # projection_matrix P is 4x4
    perspective_patches = []
    for i in range(len(patch.control_points)):
        c = patch.control_points[i]
        w = patch.weights[i]
        # Homogeneous coordinate in eye space
        eye_h = [w * c.x, w * c.y, w * c.z, w]
        # Transform
        persp_h = projection_matrix * eye_h
        # Perspective coordinates
        wx, wy, wz, ww = persp_h
        if ww == 0:
            continue # Degenerate
        x_hat = wx / ww
        y_hat = wy / ww
        z_hat = wz / ww
        w_hat = ww
        perspective_patches.append({
            'c_hat': (x_hat, y_hat, z_hat),
            'w_hat': w_hat
        })

    # Step 3: Define Pixel Planes
    b_s = 2 * (pixel_s / h) - 1 + pixel_s / (2 * h)
    b_t = 2 * (pixel_t / h) - 1 + pixel_t / (2 * h)

    # Step 4: Construct Rational B-Splines for Intersection
    # Compute coefficients alpha_i, beta_i, gamma_i
    # alpha_i = x_hat_i - w_hat_i * b_s
    # beta_i = y_hat_i - w_hat_i * b_t
    # gamma_i = a_i - w_hat_i * isovalue (where a_i is attribute value at control point)
    coeffs = []
    for p in perspective_patches:
        # Assume patch has attribute values a_i associated with control points
        a_i = patch.attributes[i] # [G] Assuming attribute access
        alpha = p['c_hat'][0] - p['w_hat'] * b_s
        beta = p['c_hat'][1] - p['w_hat'] * b_t
        gamma = a_i - p['w_hat'] * isovalue
        coeffs.append((alpha, beta, gamma))

    # Construct B-spline representation P_i(u) and delta_i(u)
    # This involves building the B-spline basis functions and coefficients
    # For simplicity, we represent the patch as a callable function or data structure
    # that can be subdivided.
    initial_patch = B_Spline_Patch(coeffs, patch.degree, patch.knots)
    
    # Step 5: Initialize
    L = [initial_patch]
    S_I = []
    S_S = []

    # Step 6: Recursive Subdivision Loop
    while L:
        current_patch = L.pop()
        
        # Step 6b: OBB Construction
        u_c = current_patch.domain_center()
        jacobian = current_patch.jacobian(u_c)
        # Select two directions with largest magnitudes from partial derivatives
        # Let partials be p1, p2, p3
        partials = [jacobian[:, 0], jacobian[:, 1], jacobian[:, 2]]
        magnitudes = [norm(p) for p in partials]
        # Sort indices by magnitude descending
        sorted_indices = sorted(range(3), key=lambda k: magnitudes[k], reverse=True)
        idx1, idx2, idx3 = sorted_indices[0], sorted_indices[1], sorted_indices[2]
        
        v1 = normalize(partials[idx1])
        v3 = normalize(cross(partials[idx1], partials[idx2]))
        v2 = cross(v3, v1)
        
        center_point = current_patch.evaluate(u_c)
        
        # Step 6c: OBB Projection
        # Project coefficients onto planes at center_point with normals +/- v1, +/- v2, +/- v3
        # Determine min/max bounds for each normal
        obb_bounds = compute_obb_bounds(current_patch.control_points, center_point, v1, v2, v3)
        
        # Step 6d: Culling
        if not origin_in_obb(obb_bounds):
            # Check sign changes in gamma and delta coefficients
            gamma_coeffs = [c[2] for c in current_patch.coeffs]
            delta_coeffs = current_patch.delta_coeffs # [G] Assuming delta coeffs are stored/computed
            
            has_gamma_sign_change = has_sign_change(gamma_coeffs)
            has_delta_sign_change = has_sign_change(delta_coeffs)
            
            if not has_gamma_sign_change or not has_delta_sign_change:
                continue # Discard patch
            else:
                # Silhouette Detection
                # Construct Q patch and solve
                u_sol = solve_silhouette_patch(current_patch, epsilon)
                if u_sol is not None:
                    # Verify weighted silhouette condition
                    # delta(u), eta(u), gamma(u) < w(u) * epsilon
                    if verify_silhouette_condition(current_patch, u_sol, epsilon):
                        S_S.append(u_sol)
        else:
            # Step 6e: Refinement
            # Construct Q patch for NC test
            # Q = (gamma, delta, eta)
            q_patch = construct_q_patch(current_patch)
            
            # NC Test
            if not normal_cone_test(q_patch):
                # Subdivide
                subpatches = current_patch.subdivide()
                L.extend(subpatches)
            else:
                # Newton's Method
                u_sol = newton_raphson(q_patch, epsilon)
                if u_sol is not None:
                    # Verify intersection condition
                    # |alpha(u)|, |beta(u)|, |gamma(u)| < w(u) * epsilon
                    if verify_intersection_condition(current_patch, u_sol, epsilon):
                        S_I.append(u_sol)

    # Step 8: Filtering
    S = filter_duplicates(S_I + S_S)
    return S
```

## Subtopics

### [OBB-based Ray Tracing Termination](24393-obb-based-ray-tracing-termination.md)
This method provides a termination criterion for the recursive subdivision of parametric patches in ray-isosurface intersection, determining when a patch is sufficiently simple to be solved uniquely using Newton's method. It distinguishes itself from sibling methods by using Oriented Bounding Box (OBB) coefficient sign changes to detect potential multiple intersections (folds or self-intersections) within a patch, thereby preventing Newton's method from converging to the wrong root or failing due to poor initial guesses. It builds on [Recursive Subdivision Ray-Frustum/Isosurface Intersection](24375-recursive-subdivision-ray-frustum-isosurface-intersection.md).

## Operating characteristics
- **Time Complexity:** A single subdivision step is $O((d+1)^3)$, where $d$ is the largest degree of the three parametric directions [S1].
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:**
  - On 'Bimba' dataset (27x45x9 patches, tricubic/tricubic): OBB method took 0.27s mean time per frame with 1.17/0.49 mean/std list size, compared to AABB which took 0.81s with 2,090,467 mean subdivisions [S1].
  - On 'Torso' dataset (2,321,045 patches, trilinear/trilinear): OBB method took 0.83s mean time per frame with 1.09/0.40 mean/std list size, compared to AABB which took 1.43s with 14,913,568 mean subdivisions [S1].
  - The proposed OBB is on average about three times faster than an OBB computed using Principal Component Analysis (PCA) on coefficients, with similar subdivision counts [S1].
- **Strengths:** Detects type 3 silhouette intersections which are missed by standard ray tracing and pixel subdivision sampling. OBB provides a good trade-off between tightness (convex hull) and speed (AABB) [S1].
- **Limitations:** Approximation validity: The OBB based on the first-order Taylor series is not initially useful because the bounding box is computed from a linear approximation. However, as the parametric interval decreases with increasing subdivision level $l$, the approximation quality increases and the OBB encloses the coefficients more tightly [S1].
- **When to use:** When high-order parametric geometry (NURBS/Bézier) is used and silhouette detection is required.
- **When not to use:** When only direct intersections (types 1 and 2) are needed and performance is critical, as standard ray tracing is faster.

## Background
The method was introduced in the paper "Direct Isosurface Visualization of Hex-Based High-Order Geometry and Attribute Representations" [S1]. It addresses the limitation of standard ray tracing which only finds points where the ray intersects the surface (types 1 and 2), by also finding silhouette points (type 3) where the ray misses the surface but the surface is visible within the pixel frustum [S1].

## Sources
[S1] Direct Isosurface Visualization of Hex-Based High-Order Geometry and Attribute Representations, https://doi.org/10.1109/tvcg.2011.103, fetched 2026-10-27
