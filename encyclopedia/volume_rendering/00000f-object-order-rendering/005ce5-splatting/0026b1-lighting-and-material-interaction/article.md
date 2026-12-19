# Lighting and Material Interaction


    ## Overview
    This family defines how geometric primitives in splat-based rendering interact with light sources and how their material properties are defined or modified [G]. It addresses the gap between raw primitive parameters (position, covariance, opacity) and the final perceived color by introducing illumination models, normal estimation, and direct editing techniques [G]. It differs from sibling methods like [3D Gaussian Splatting](2812-3d-gaussian-splatting.md) by explicitly separating the *appearance definition* (painting) and *illumination calculation* (relighting) from the core rasterization and compositing pipeline, allowing for dynamic lighting and post-hoc material editing without full re-optimization [G].

    ## Shared principles

    ## Subtopics

    ### [Photon Splatting](2832-photon-splatting.md)
    Photon Splatting captures direct illumination by projecting photons from light sources onto scene geometry and storing them in a sparse voxel octree. It solves the problem of efficiently accumulating incoming radiance for subsequent indirect illumination calculations by treating light-view map pixels as photons. It differs from [Per-Splat Relighting](3371-per-splat-relighting.md) by focusing on the initial capture and storage of direct light energy into the voxel structure rather than per-surface lighting updates. When to choose: Use this method when the scene requires efficient accumulation of direct illumination for subsequent indirect lighting calculations within sparse voxel structures.
    ```python
    def splat_photons(light_view_map, octree_leaves):
        # One thread per pixel in light_view_map
        for pixel in light_view_map:
            world_pos = pixel.world_position
            solid_angle = pixel.subtended_solid_angle
            # Find leaf node in octree based on world position
            leaf = octree_leaves.find_leaf(world_pos)
            # Photon data: direction and energy proportional to solid angle
            energy = solid_angle
            direction = normalize(light_position - world_pos)
            # Atomic add required for concurrent updates on 16-bit normalized buffer
            leaf.buffer.atomic_add(energy, direction)

    def transfer_to_neighbors(octree_leaves):
        # Six passes, two for each axis (x, y, z)
        for axis in ['x', 'y', 'z']:
            # Pass 1: Add current node's data to the neighbor in positive direction
            for leaf in octree_leaves:
                neighbor = leaf.get_neighbor(axis, direction=+1)
                neighbor.buffer += leaf.buffer
            # Pass 2: Copy summed data from neighbor back to current node
            for leaf in octree_leaves:
                neighbor = leaf.get_neighbor(axis, direction=+1)
                leaf.buffer = neighbor.buffer
    ```

    ### [Splat Painting](2839-splat-painting.md)
    Splat Painting is a direct manipulation technique for editing the appearance of Gaussian Splatting models by applying color changes via a 3D brush. It solves the problem of post-hoc recolorization, such as restoring faded pigments or adding shadows, without requiring full scene re-optimization. Unlike methods that reoptimize primitive colors (which preserves texture but may alter shading) or direct painting (which erases shading and texture), Splat Painting achieves sharper boundaries by updating only the parameters of the albedo Gaussians while keeping the shading and residual Gaussians untouched. When to choose: Use this technique for post-hoc recolorization or editing Gaussian splat models without full re-optimization, particularly when preserving existing texture and shading is required.
    ```python
    def rgb_to_hsv(rgb):
        r, g, b = rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0
        max_c, min_c = max(r, g, b), min(r, g, b)
        l = (max_c + min_c) / 2.0
        if max_c == min_c:
            h = s = 0.0
        else:
            d = max_c - min_c
            s = d / (2.0 - max_c - min_c) if l > 0.5 else d / (max_c + min_c)
            if max_c == r: h = (g - b) / d + (6.0 if g < b else 0.0)
            elif max_c == g: h = (b - r) / d + 2.0
            else: h = (r - g) / d + 4.0
            h /= 6.0
        return (h, s, l)

    def hsv_to_rgb(hsv):
        h, s, l = hsv
        if s == 0:
            r = g = b = l
        else:
            max_c = l + s - l * s if l >= 0.5 else l * (1.0 + s)
            min_c = 2.0 * l - max_c
            v = (max_c - min_c) / s
            h = h * 6.0
            sector = int(h)
            f = h - sector
            p = min_c
            q = min_c + f * v
            t = min_c + (1.0 - f) * v
            if sector == 0: r, g, b = max_c, t, p
            elif sector == 1: r, g, b = q, max_c, p
            elif sector == 2: r, g, b = p, max_c, t
            elif sector == 3: r, g, b = p, q, max_c
            elif sector == 4: r, g, b = t, p, max_c
            else: r, g, b = max_c, p, q
        return (int(r * 255), int(g * 255), int(b * 255))

    def splat_paint(primitives, brush_center, brush_radius, target_color, mode="basic"):
        """
        primitives: list of Gaussian objects with attributes .center, .color
        brush_center: tuple (x, y, z)
        brush_radius: float
        target_color: tuple (r, g, b) with 16-bit precision
        mode: "basic", "hue_sat", or "albedo_only"
        """
        for prim in primitives:
            dx = prim.center.x - brush_center[0]
            dy = prim.center.y - brush_center[1]
            dz = prim.center.z - brush_center[2]
            distance_sq = dx*dx + dy*dy + dz*dz
            
            if distance_sq <= brush_radius * brush_radius:
                if mode == "basic":
                    prim.color = target_color
                elif mode == "hue_sat":
                    orig_h, orig_s, orig_v = rgb_to_hsv(prim.color)
                    tgt_h, tgt_s, _ = rgb_to_hsv(target_color)
                    prim.color = hsv_to_rgb((tgt_h, tgt_s, orig_v))
                elif mode == "albedo_only":
                    # [G] Assumes intrinsic decomposition stores albedo separately
                    prim.albedo = target_color
                # [G] Smooth falloff blending based on distance is supported by 16-bit channels
                # Exact falloff function not specified in sources
    ```

    ### [Per-Splat Relighting](3371-per-splat-relighting.md)
    Per-Splat Relighting computes a lighting multiplier for a Gaussian splat based on its geometric properties (normal), ambient occlusion, and confidence, allowing for dynamic illumination of splat clouds. It differs from [Photon Splatting](2832-photon-splatting.md) by calculating lighting analytically per splat rather than storing photon densities, and from [Splat Painting](2839-splat-painting.md) by explicitly modeling light interaction rather than treating color as a static attribute. When to choose: Use this approach for dynamic illumination of splat clouds where analytical per-splat lighting is preferred over storing photon densities.
    ```python
    def per_splat_relighting(splat_lighting, splat_index, world_position, light_rig, ambient, unlit_level, gain):
        # Step 1: Unpack lighting record
        record = splat_lighting[splat_index]
        oct_normal = vec2(record.r, record.g)
        ao = record.b
        confidence = record.a

        # Step 2: Normalize normal
        world_normal = oct_to_vec3(oct_normal)
        normal_length = length(world_normal)
        if normal_length > 0:
            world_normal = world_normal / normal_length
        else:
            world_normal = vec3(0, 0, 1)

        # Step 3: Loop over lights
        direct = vec3(0, 0, 0)
        num_lights = len(light_rig) // 4
        
        for i in range(num_lights):
            base_idx = i * 4
            light_dir_vec = light_rig[base_idx + 0] # vec4
            tint = light_rig[base_idx + 1]           # vec4
            setup = light_rig[base_idx + 2]          # vec4
            spot_dir = light_rig[base_idx + 3]       # vec4
            
            to_light = light_dir_vec.xyz
            attenuation = 1.0
            
            light_type = int(tint.a + 0.5)
            
            if light_type != 0:
                relative = to_light - world_position
                dist = length(relative)
                if dist < 1e-6:
                    continue
                to_light = relative / dist
                attenuation = omni_attenuation(dist, setup.r, setup.g)
                
                if light_type == 2: # Spot light
                    cone_cosine = max(dot(-to_light, spot_dir.xyz), setup.b)
                    rim = (1.0 - cone_cosine) / max(1e-4, 1.0 - setup.b)
                    attenuation *= 1.0 - pow(clamp(rim, 0, 1), setup.a)
            
            direct += tint.rgb * attenuation * max(dot(world_normal, to_light), 0)

        # Step 4: Compute irradiance
        irradiance = ambient * ao + direct * confidence
        
        # Step 5: Return result
        return unlit_level + gain * irradiance

    def omni_attenuation(dist, inv_range, decay):
        return max(1.0 - (dist * inv_range)**4, 0)**2 * dist**(-decay)

    def oct_to_vec3(oct_normal):
        # Standard octahedral normal decoding [G]
        v = vec3(oct_normal.x, oct_normal.y, 1.0 - abs(oct_normal.x) - abs(oct_normal.y))
        if v.z < 0:
            v.xy = (1.0 - abs(v.y)) * sign(v.x) * vec2(1.0, 1.0) + (1.0 - abs(v.x)) * sign(v.y) * vec2(1.0, 1.0)
        return normalize(v)
    ```

    ## Background
    The integration of lighting and material interaction into splatting is a recent development driven by the rise of 3D Gaussian Splatting (3DGS) [G]. Traditional splatting methods often assumed fixed, baked-in colors [G]. The need for dynamic lighting and editable materials led to the development of per-splat relighting techniques that estimate normals and ambient occlusion from the splat parameters [G]. Similarly, the sparse nature of splat representations necessitated new painting tools that operate directly on the Gaussian primitives rather than the rendered image [G]. Photon splatting adapts classical photon mapping concepts to the sparse voxel structures used in modern splatting to handle complex indirect lighting [G].

    ## Sources
