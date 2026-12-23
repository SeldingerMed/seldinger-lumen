"""Tube-intrinsic barrier as a native AVBD constraint, over a deformable wall.

Injected into the forked SolverVBD's per-color rigid solve. Adds BOTH the barrier
reaction force and its Hessian (κ·eᵣ⊗eᵣ) to the per-body 6×6 system so contact is
treated *implicitly* with inertia + cable joints — what makes stiff contact stable
in VBD (doc §3.5). The lumen radius is the SHARED field R(s,θ) = R0 + w(s,θ): the
barrier reads the deformed radius and deposits the contact normal load onto the
wall cell, so the HGO wall (lumen.newton.hgo_wall) and the contact share R
(doc §3.5.6). With w≡0 the wall is rigid.

Barrier (doc §3.5.3): compliant fast tier E=½κδ² or bounded IPC-log option; the
rigorous penetration-free IPC is the accurate tier (§3.3).

Precision (#21): geometry arrays are float32 here (Warp GPU throughput), while
lumen.core.frame is float64. The resulting s/r differences are ~1e-6 at the
scales we run — negligible and an intentional speed/precision trade. Promote the
arrays to float64 only if very long centerlines or large coordinates demand it.
"""

from __future__ import annotations

import warp as wp


@wp.func
def _bore_drag(a: int, b: int, u: float, delta: wp.vec3, old_wire: wp.vec3,
               load: float, mu: float, dt: float, two_way: int,
               pose: wp.array(dtype=wp.transform), previous: wp.array(dtype=wp.transform),
               forces: wp.array(dtype=wp.vec3), blocks: wp.array(dtype=wp.mat33)):
    # Hold the material coordinates fixed across the step. Measure the
    # axial gap in each pose's OWN frame so a common turn gives no slip.
    link = wp.transform_get_translation(pose[b]) - wp.transform_get_translation(pose[a])
    length = wp.length(link)
    axis = wp.normalize(link)
    pa = wp.transform_get_translation(previous[a])
    old_link = wp.transform_get_translation(previous[b]) - pa
    gap = wp.dot(delta, axis)
    slip = gap - wp.dot(old_wire - pa - u * old_link, wp.normalize(old_link))
    # Coulomb sliding, linear within 1 mm/s of rest (model parameter).
    stiffness = mu * load / wp.max(wp.abs(slip), dt)
    axial = stiffness * slip
    if two_way == 1 and length > 0.0:
        # The axis also moves. Its gap derivatives are -arm and +arm.
        # This force couple moves the catheter reaction to the wire's
        # contact point, balancing the moment as well as the resultant.
        arm = (delta - gap * axis) / length
        wp.atomic_add(forces, a, axial * arm)
        wp.atomic_add(forces, b, -axial * arm)
        # PSD diagonal approximation, as for the axial/wire blocks below.
        h = stiffness * wp.outer(arm, arm)
        wp.atomic_add(blocks, a, h)
        wp.atomic_add(blocks, b, h)
    return axial, stiffness * wp.outer(axis, axis)


@wp.func
def _bow(axis: wp.vec3, neighbor: wp.vec3):
    cosine = wp.dot(axis, neighbor)
    c = wp.max(0.0, cosine)
    return (cosine * axis - neighbor) / (1.0 + c + wp.sqrt(2.0 + 2.0 * c))


@wp.func
def _bend(a: wp.vec3, b: wp.vec3, before: wp.vec3, after: wp.vec3):
    # Same dimensionless midpoint bow as paired_tree._bore_path. Missing
    # adjacent links use the turn at the opposite end, never another env.
    axis = wp.normalize(b - a)
    g = wp.vec3(0.0)
    if wp.length(a - before) > 0.0:
        g = -_bow(axis, wp.normalize(a - before))
    if wp.length(after - b) > 0.0:
        right = _bow(axis, wp.normalize(after - b))
        if wp.length(a - before) > 0.0:
            # Only the common turn belongs to this link. A single
            # sharp corner (e.g. at the shaped tip) stays at its node.
            denom = wp.dot(g, g) + wp.dot(right, right)
            if denom > 0.0:
                g = (wp.max(0.0, wp.dot(g, right)) / denom) * (g + right)
        else:
            g = right
    return g


@wp.func
def _wire_bend(p: wp.vec3, q: wp.vec3, before: wp.vec3, after: wp.vec3,
               c0: wp.vec3, c1: wp.vec3, cn: wp.vec3, cm: wp.vec3, band: float):
    g = _bend(p, q, before, after)
    if band > 0.0:
        axis = wp.normalize(q - p)
        for end in range(2):
            a = c0 if end == 0 else cn
            b = c1 if end == 0 else cm
            if wp.length(after - q) > 0.0:
                dist = wp.max(wp.length(p - a), wp.length(q - b))
                g += wp.max(0.0, 1.0 - dist / band) * (_bow(axis, wp.normalize(after - q)) - g)
            if wp.length(p - before) > 0.0:
                dist = wp.max(wp.length(q - a), wp.length(p - b))
                g += wp.max(0.0, 1.0 - dist / band) * (-_bow(axis, wp.normalize(p - before)) - g)
    return g


@wp.func
def _facet(a: wp.vec3, b: wp.vec3, g: wp.vec3, j: int):
    if j == 8:
        return b
    u = float(j) * 0.125
    v = 4.0 * u * (1.0 - u)
    g2 = wp.dot(g, g)
    d = 1.0 - g2
    height = wp.length(b - a) * v / (d + wp.sqrt(d * d + 4.0 * g2 * v))
    return a + u * (b - a) + height * g


@wp.func
def _closest(p: wp.vec3, pose: wp.array(dtype=wp.transform), ids: wp.array(dtype=wp.int32),
             first: int, last: int):
    # A facet cannot extend farther from its parent chord than half a
    # link. Seed with a real node distance, then prune by that bound.
    best = float(1.e30)
    bk = first
    bu = float(0.0)
    foot = wp.vec3(0.0)
    for k in range(first, last):
        a = wp.transform_get_translation(pose[ids[k]])
        if wp.length(p - a) < best:
            best = wp.length(p - a)
            bk = wp.min(k, last - 2)
            bu = float(k - bk)
            foot = a
    for k in range(first, last - 1):
        a = wp.transform_get_translation(pose[ids[k]])
        b = wp.transform_get_translation(pose[ids[k + 1]])
        if wp.length(p - 0.5 * (a + b)) > best + wp.length(b - a):
            continue
        before = wp.transform_get_translation(pose[ids[wp.max(first, k - 1)]])
        after = wp.transform_get_translation(pose[ids[wp.min(last - 1, k + 2)]])
        g = _bend(a, b, before, after)
        left = a
        for j in range(8):
            right = _facet(a, b, g, j + 1)
            edge = right - left
            u = wp.clamp(wp.dot(p - left, edge) / wp.max(wp.dot(edge, edge), 1.e-12), 0.0, 1.0)
            point = left + u * edge
            distance = wp.length(p - point)
            if distance <= best:
                best = distance
                bk = k
                bu = (float(j) + u) * 0.125
                foot = point
            left = right
    return bk, bu, foot


_Fade = wp.types.vector(length=7, dtype=wp.float32)


@wp.kernel
def accumulate_coaxial_coupling(
    color_group: wp.array(dtype=wp.int32),
    gw_mask: wp.array(dtype=wp.int32),         # 1 for guidewire bodies (the ones constrained)
    body_q: wp.array(dtype=wp.transform),
    cath_ids: wp.array(dtype=wp.int32),        # catheter body indices, grouped per env, ordered along each rod
    n_cath: int,
    n_cath_per_env: int,
    n_assembly_per_env: int,
    r_inner: float,                            # catheter inner-lumen radius the gw rides within
    kappa: float, d_hat: float, two_way: int,
    previous: wp.array(dtype=wp.transform), mu: float, dt: float,
    body_forces: wp.array(dtype=wp.vec3),
    body_hessian_ll: wp.array(dtype=wp.mat33),
    drag: wp.array(dtype=wp.float32),
    torques: wp.array(dtype=wp.vec3),
):
    """Sliding coaxial coupling (L0d.2b): keep each guidewire node within the catheter's
    inner lumen. The catheter centerline is read LIVE from body_q (no host rebuild) — so
    as the catheter bends, the gw is barriered to follow, with optional axial friction
    from the relative motion of the two material points. Structurally the tube barrier, but the 'wall' is the
    dynamic catheter axis and the barrier pulls INWARD (gw stays inside, r < r_inner).

    two_way=1 (L0d.2d): the catheter feels the equal-opposite reaction — the contact
    force is split (Newton's third law) onto the two catheter nodes of the nearest
    segment by the barycentric weight, so a stiff guidewire pushes/straightens the
    catheter (a responsive catheter, not a rigid tube). two_way=0 is the one-way model."""
    t = wp.tid()
    bid = color_group[t]
    if gw_mask[bid] == 0:
        return
    p = wp.transform_get_translation(body_q[bid])
    env = bid // n_assembly_per_env
    cath0 = env * n_cath_per_env
    cathN = cath0 + n_cath_per_env
    if cath0 < 0 or cathN > n_cath or n_cath_per_env < 2:
        return
    # a guidewire node axially BEYOND either catheter opening has telescoped out — it's
    # free there, not riding inside, so no coupling (CodeRabbit #22).
    c0 = wp.transform_get_translation(body_q[cath_ids[cath0]])
    c1 = wp.transform_get_translation(body_q[cath_ids[cath0 + 1]])
    cn = wp.transform_get_translation(body_q[cath_ids[cathN - 1]])
    cm = wp.transform_get_translation(body_q[cath_ids[cathN - 2]])
    # One sample for every crossing, not just the first or last. A wire
    # node exactly in the plane owns the sample instead of either edge.
    # Use neighbours in rod order, including for interleaved body ids.
    prev = bid
    other = bid
    if t > 0 and color_group[t - 1] // n_assembly_per_env == env:
        prev = color_group[t - 1]
    if t + 1 < color_group.shape[0] and color_group[t + 1] // n_assembly_per_env == env:
        other = color_group[t + 1]
    before = wp.transform_get_translation(body_q[prev])
    q = wp.transform_get_translation(body_q[other])
    after = q
    if t + 2 < color_group.shape[0] and color_group[t + 2] // n_assembly_per_env == env:
        after = wp.transform_get_translation(body_q[color_group[t + 2]])
    band = r_inner if n_cath_per_env > 2 else 0.0
    bend = _wire_bend(p, q, before, after, c0, c1, cn, cm, band)
    earlier = before
    if t > 1 and color_group[t - 2] // n_assembly_per_env == env:
        earlier = wp.transform_get_translation(body_q[color_group[t - 2]])
    incoming = _wire_bend(before, p, earlier, q, c0, c1, cn, cm, band)
    shaft = float(1.0)
    fades = _Fade(1.0)
    for end in range(2):
        center = c0 if end == 0 else cn
        axis = wp.normalize(c1 - c0) if end == 0 else wp.normalize(cn - cm)
        rim_id = cath_ids[cath0] if end == 0 else cath_ids[cathN - 1]
        # Fade the inside node's shaft sample as the intersection
        # approaches that node from either side. The rim takes its place.
        zb = wp.dot(before - center, axis)
        for j in range(8):
            zr = wp.dot(_facet(before, p, incoming, j + 1) - center, axis)
            if zb == 0.0 or zb * zr < 0.0:
                u = float(0.0)
                if zb != 0.0:
                    u = zb / (zb - zr)
                shaft = wp.min(shaft, 1.0 - (float(j) + u) * 0.125)
            zb = zr
        # Own the left endpoint of each facet. Include the last node
        # once even when the outgoing link is absent.
        left = p
        for j in range(8):
            if other == bid and j > 0:
                break
            right = _facet(p, q, bend, j + 1)
            zl = wp.dot(left - center, axis)
            zr = wp.dot(right - center, axis)
            if zl != 0.0 and zl * zr >= 0.0:
                left = right
                continue
            u = float(0.0)
            if zl != 0.0:
                u = zl / (zl - zr)
            weight = (float(j) + u) * 0.125
            # Fade both vertices bracketing each intersection, even
            # when this one link crosses multiple opening planes.
            if j > 0:
                fades[j - 1] = wp.min(fades[j - 1], u)
            if j < 7:
                fades[j] = wp.min(fades[j], 1.0 - u)
            if zl == 0.0 and zr == 0.0 and j > 0:
                left = right
                continue
            shaft = wp.min(shaft, weight)
            delta = left - center + u * (right - left)
            left = right
            offset = delta - wp.dot(delta, axis) * axis
            dist = wp.length(offset)
            if dist > r_inner - d_hat:
                normal = wp.normalize(offset)
                reaction = (kappa * (dist - (r_inner - d_hat))) * normal
                # Both rods update from the same gap. Bound the relative
                # transverse step by the sum of the two diagonal blocks.
                block = (1.0 + float(two_way)) * kappa * (wp.identity(n=3, dtype=float) - wp.outer(axis, axis))
                if two_way == 1:
                    # Move the chord reaction to its actual rim crossing.
                    moment = wp.cross(p - center + weight * (q - p), reaction)
                    wp.atomic_add(torques, bid, (1.0 - weight) * moment)
                    wp.atomic_add(torques, other, weight * moment)
                if mu > 0.0:
                    old_p = wp.transform_get_translation(previous[bid])
                    old_q = wp.transform_get_translation(previous[other])
                    segment = cath0 if end == 0 else cathN - 2
                    axial, h_axial = _bore_drag(
                        cath_ids[segment], cath_ids[segment + 1], float(end), p - center + weight * (q - p),
                        old_p + weight * (old_q - old_p), wp.length(reaction), mu, dt,
                        two_way, body_q, previous, body_forces, body_hessian_ll)
                    reaction = reaction + axial * axis
                    block = block + h_axial
                    wp.atomic_add(drag, env, axial)
                wp.atomic_add(body_forces, bid, -(1.0 - weight) * reaction)
                wp.atomic_add(body_forces, other, -weight * reaction)
                wp.atomic_add(body_hessian_ll, bid, (1.0 - weight) * block)
                wp.atomic_add(body_hessian_ll, other, weight * block)
                if two_way == 1:
                    wp.atomic_add(body_forces, rim_id, reaction)
                    wp.atomic_add(body_hessian_ll, rim_id, block)
    # Retain nodal contact. On a curved pair distribute one extra
    # sample over the seven interior vertices of each wire link. Fade
    # near the rim, which has its own reaction at the exact crossing.
    for sample in range(8):
        scale = shaft
        point = p
        weight = float(0.0)
        if sample > 0:
            if other == bid:
                break
            point = _facet(p, q, bend, sample)
            weight = float(sample) * 0.125
            scale = fades[sample - 1] / 7.0
        if scale == 0.0 or wp.dot(point - c0, c1 - c0) < 0.0 or wp.dot(point - cn, cn - cm) > 0.0:
            continue
        bk, bu, foot = _closest(point, body_q, cath_ids, cath0, cathN)
        radial = point - foot
        r = wp.length(radial)
        dwall = r_inner - r
        if dwall >= d_hat:
            continue
        er = wp.normalize(radial)
        ca = cath_ids[bk]
        cb = cath_ids[bk + 1]
        a = wp.transform_get_translation(body_q[ca])
        b = wp.transform_get_translation(body_q[cb])
        axis = wp.normalize(b - a)
        if sample > 0:
            # Fade the extra sample continuously as both links straighten.
            # Use midpoint heights relative to the contact activation band.
            prior = wp.transform_get_translation(body_q[cath_ids[wp.max(cath0, bk - 1)]])
            following = wp.transform_get_translation(body_q[cath_ids[wp.min(cathN - 1, bk + 2)]])
            bow = wp.length(_bend(a, b, prior, following)) * wp.length(b - a)
            bow += wp.length(bend) * wp.length(q - p)
            scale *= wp.min(1.0, bow / wp.max(2.0 * d_hat, 1.e-12))
        f = (-scale * kappa * (d_hat - dwall)) * er
        # Keep the radial direction in the implicit block even when the
        # closest facet is not parallel to its parent chord.
        tangent = wp.normalize(wp.cross(er, wp.cross(axis, er)))
        h = (1.0 + float(two_way)) * scale * kappa * (wp.identity(n=3, dtype=float) - wp.outer(tangent, tangent))
        if two_way == 1:
            wire_arm = point - (p + weight * (q - p))
            cath_arm = foot - (a + bu * (b - a))
            wire_moment = wp.cross(wire_arm, f)
            cath_moment = wp.cross(f, cath_arm)
            wp.atomic_add(torques, bid, (1.0 - weight) * wire_moment)
            wp.atomic_add(torques, other, weight * wire_moment)
            wp.atomic_add(torques, ca, (1.0 - bu) * cath_moment)
            wp.atomic_add(torques, cb, bu * cath_moment)
        if mu > 0.0:
            old_p = wp.transform_get_translation(previous[bid])
            old_q = wp.transform_get_translation(previous[other])
            # Slip follows the parent material links, not facet indices.
            axial, h_axial = _bore_drag(
                ca, cb, bu, p + weight * (q - p) - a - bu * (b - a),
                old_p + weight * (old_q - old_p), wp.length(f), mu, dt,
                two_way, body_q, previous, body_forces, body_hessian_ll)
            f = f - axial * axis
            h = h + h_axial
            wp.atomic_add(drag, env, axial)
        wp.atomic_add(body_forces, bid, (1.0 - weight) * f)
        wp.atomic_add(body_hessian_ll, bid, (1.0 - weight) * h)
        if sample > 0:
            wp.atomic_add(body_forces, other, weight * f)
            wp.atomic_add(body_hessian_ll, other, weight * h)
        if two_way == 1:
            wp.atomic_add(body_forces, ca, -(1.0 - bu) * f)
            wp.atomic_add(body_forces, cb, -bu * f)
            wp.atomic_add(body_hessian_ll, ca, (1.0 - bu) * h)
            wp.atomic_add(body_hessian_ll, cb, bu * h)


@wp.func
def _barrier_dd(d: float, d_hat: float, kappa: float, mode: int):
    """Return (b'(d), b''(d)) for the wall-distance barrier (see module docstring)."""
    if mode == 1:
        dd = wp.max(d, 0.05 * d_hat)
        ln = wp.log(dd / d_hat)
        diff = dd - d_hat
        bp = -kappa * (2.0 * diff * ln + diff * diff / dd)
        bpp = -kappa * (2.0 * ln + 4.0 * diff / dd - diff * diff / (dd * dd))
        bp = wp.max(bp, -50.0 * kappa * d_hat)
        return bp, wp.clamp(bpp, 0.0, 200.0 * kappa)
    return -kappa * (d_hat - d), kappa


@wp.kernel
def accumulate_tube_barrier(
    color_group: wp.array(dtype=wp.int32),
    wire_mask: wp.array(dtype=wp.int32),
    body_radius: wp.array(dtype=wp.float32),  # per-contact-body device surface radius
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    P: wp.array(dtype=wp.vec3),               # centerline vertices
    Tg: wp.array(dtype=wp.vec3),              # centerline tangents
    M1: wp.array(dtype=wp.vec3),              # rotation-minimizing reference normals (per vertex)
    cum_s: wp.array(dtype=wp.float32),        # cumulative arc-length (per vertex)
    M: int,
    R0_grid: wp.array(dtype=wp.float32),      # [n_envs*n_s*n_th] BASE lumen radius R0(s,θ)
    s_max: float, n_s: int, n_th: int, n_per_env: int,
    w_field: wp.array(dtype=wp.float32),      # [n_envs*n_s*n_th] radial displacement (shared R)
    kappa: float, d_hat: float, mode: int,
    mu_along: float, mu_across: float, gamma_fric: float, dt: float,  # anisotropic friction
    body_forces: wp.array(dtype=wp.vec3),     # in/out
    body_hessian_ll: wp.array(dtype=wp.mat33),  # in/out
    wall_load: wp.array(dtype=wp.float32),    # [n_s*n_th] accumulated normal load (out)
):
    t = wp.tid()
    bid = color_group[t]
    if wire_mask[bid] == 0:
        return
    p = wp.transform_get_translation(body_q[bid])
    best = float(1.0e30)
    bj = int(0)
    bu = float(0.0)
    for j in range(M - 1):
        a = P[j]
        ab = P[j + 1] - a
        L2 = wp.dot(ab, ab)
        u = wp.clamp(wp.dot(p - a, ab) / L2, 0.0, 1.0)
        dd = p - (a + u * ab)
        d2 = wp.dot(dd, dd)
        if d2 < best:
            best = d2
            bj = j
            bu = u
    # #22 — open vessel ends: a node axially past either opening has left the
    # vessel; no wall contact there (don't deposit load at a boundary cell).
    if wp.dot(p - P[0], Tg[0]) < 0.0 or wp.dot(p - P[M - 1], Tg[M - 1]) > 0.0:
        return
    a = P[bj]
    foot = a + bu * (P[bj + 1] - a)
    tang = wp.normalize(Tg[bj] + bu * (Tg[bj + 1] - Tg[bj]))
    radial = (p - foot) - wp.dot(p - foot, tang) * tang
    r = wp.length(radial)
    er = radial / (r + 1.0e-9)

    # arc-length from the true cumulative lengths (matches lumen.core.frame)
    s = cum_s[bj] + bu * (cum_s[bj + 1] - cum_s[bj])
    i_s = wp.clamp(int(s / s_max * float(n_s - 1) + 0.5), 0, n_s - 1)
    # theta in the rotation-minimizing frame (non-degenerate for any centerline)
    m1 = M1[bj] - wp.dot(M1[bj], tang) * tang
    m1 = m1 / (wp.length(m1) + 1.0e-9)
    m2 = wp.cross(tang, m1)
    theta = wp.atan2(wp.dot(radial, m2), wp.dot(radial, m1))
    th01 = (theta + 3.14159265) / 6.2831853
    i_th = int(th01 * float(n_th)) % n_th
    # per-env wall block: each env has its own R0/w/load grid of n_s*n_th cells, so a
    # body's contact reads/writes its OWN env's wall (env = body id / bodies-per-env).
    env = bid // n_per_env
    cell = env * (n_s * n_th) + i_s * n_th + i_th

    R_eff = R0_grid[cell] + w_field[cell]      # SHARED radius: base R0(s,θ) + deformation
    dwall = R_eff - (r + body_radius[bid])     # clearance from device SURFACE to wall
    if dwall < d_hat:
        bp, bpp = _barrier_dd(dwall, d_hat, kappa, mode)
        body_forces[bid] = body_forces[bid] + bp * er
        body_hessian_ll[bid] = body_hessian_ll[bid] + bpp * wp.outer(er, er)
        fn = -bp                               # normal load magnitude (>0)
        wp.atomic_add(wall_load, cell, fn)
        # --- anisotropic, fiber-aligned friction, implicit (doc §3.5.5) ---
        if mu_across > 0.0 or mu_along > 0.0:
            # Newton's body_qd is (linear, angular): the first three entries are the
            # node's linear velocity, the sliding the wall resists
            v_lin = wp.spatial_top(body_qd[bid])
            v_t = v_lin - wp.dot(v_lin, er) * er            # wall-tangential component
            vt_mag = wp.length(v_t)
            # fiber-aligned mu (min along fibers); default to a circumferential
            # slide direction when not yet moving, so mu is well-defined.
            circ = wp.normalize(wp.cross(tang, er))
            fiber = wp.cos(gamma_fric) * circ + wp.sin(gamma_fric) * tang
            tdir = v_t / vt_mag if vt_mag > 1.0e-9 else circ
            ca = wp.dot(tdir, fiber)
            mu = mu_across + (mu_along - mu_across) * ca * ca
            # Stribeck-regularised Coulomb: smooth through v_t=0 (sticking band of
            # width eps_v), so force is bounded and the tangent stiffness below is
            # finite -> implicit, stable at high mu (the explicit version was not).
            eps_v = 1.0e-2
            denom = wp.sqrt(vt_mag * vt_mag + eps_v * eps_v)
            body_forces[bid] = body_forces[bid] - (mu * fn / denom) * v_t
            # friction (tangent-space) Hessian, PSD, added so the AVBD solve treats
            # friction implicitly (#19). v_t ≈ Δx/dt, so the position-Hessian of the
            # velocity-based friction force carries a 1/dt factor (L7).
            c_t = mu * fn / (denom * dt)
            ident = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
            body_hessian_ll[bid] = body_hessian_ll[bid] + c_t * (ident - wp.outer(er, er))


@wp.func
def _grid_R(R0_grid: wp.array(dtype=wp.float32), w_field: wp.array(dtype=wp.float32),
            block: int, n_s: int, n_th: int, s01: float, th01: float):
    """The wall radius (base plus deformation) of one edge's [n_s][n_th] block at a fractional
    arc length s01 and angle th01 (both 0..1), read bilinearly: linear between the samples
    along s (clamped at the ends) and periodic around the angle (sample k at th01 = k / n_th),
    so the wall a node feels does not step from one sample to the next."""
    x = wp.clamp(s01, 0.0, 1.0) * float(n_s - 1)
    i0 = wp.clamp(int(wp.floor(x)), 0, wp.max(n_s - 2, 0))
    i1 = wp.min(i0 + 1, n_s - 1)
    fs = wp.clamp(x - float(i0), 0.0, 1.0)
    y = th01 * float(n_th)
    jf = wp.floor(y)
    ft = y - jf
    j0 = ((int(jf) % n_th) + n_th) % n_th
    j1 = (j0 + 1) % n_th
    c00 = block + i0 * n_th + j0
    c01 = block + i0 * n_th + j1
    c10 = block + i1 * n_th + j0
    c11 = block + i1 * n_th + j1
    r0 = (R0_grid[c00] + w_field[c00]) * (1.0 - ft) + (R0_grid[c01] + w_field[c01]) * ft
    r1 = (R0_grid[c10] + w_field[c10]) * (1.0 - ft) + (R0_grid[c11] + w_field[c11]) * ft
    return r0 * (1.0 - fs) + r1 * fs


@wp.kernel
def accumulate_tree_barrier(
    color_group: wp.array(dtype=wp.int32),
    wire_mask: wp.array(dtype=wp.int32),
    body_radius: wp.array(dtype=wp.float32),  # per-contact-body device surface radius
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    P: wp.array(dtype=wp.vec3),               # all edges' centerline vertices, concatenated
    Tg: wp.array(dtype=wp.vec3),
    M1: wp.array(dtype=wp.vec3),
    cum_s: wp.array(dtype=wp.float32),        # per-edge cumulative arc-length (each edge starts at 0)
    edge_vstart: wp.array(dtype=wp.int32),    # [n_edges] first vertex index of each edge in P
    edge_vcount: wp.array(dtype=wp.int32),    # [n_edges] vertex count per edge
    edge_smax: wp.array(dtype=wp.float32),    # [n_edges] arc length per edge
    edge_start_junc: wp.array(dtype=wp.int32),  # [n_edges] 1 if the edge's start node is a junction
    edge_end_junc: wp.array(dtype=wp.int32),    # [n_edges] 1 if the edge's end node is a junction
    n_edges: int,
    R0_grid: wp.array(dtype=wp.float32),      # [n_envs*n_edges*n_s*n_th] blended R0(s,θ)
    w_field: wp.array(dtype=wp.float32),      # [n_envs*n_edges*n_s*n_th] radial deformation
    n_s: int, n_th: int, n_per_env: int,
    kappa: float, d_hat: float, mode: int,
    mu_along: float, mu_across: float, gamma_fric: float, dt: float,
    body_forces: wp.array(dtype=wp.vec3),
    body_hessian_ll: wp.array(dtype=wp.mat33),
    wall_load: wp.array(dtype=wp.float32),    # [n_edges*n_s*n_th] (out)
):
    """Tree variant of the tube barrier: each wire node finds, on every edge, the nearest point
    of its axis, and is owned by the edge where it has the most room there (radius minus
    the distance that edge's contact rule measures: to the foot, or across the axis past an
    open outlet), then reads that edge's blended rigid radius block. Owning by room rather than by nearest axis matters where
    a thin branch leaves a wide vessel: a node inside the wide lumen can be nearer the thin
    branch's axis, and judging it against the thin wall would push it the wrong way. The §3.5.2
    branch blending is pre-baked into R0_grid at build time, so the kernel stays
    simple. Junction ends are NOT culled (a node there is transitioning between edges),
    unlike open vessel ends. Batched envs share the same edge graph but read/write
    disjoint per-env edge wall blocks: [env][edge][s][theta]."""
    t = wp.tid()
    bid = color_group[t]
    if wire_mask[bid] == 0:
        return
    p = wp.transform_get_translation(body_q[bid])
    env = bid // n_per_env
    edge_cells = n_s * n_th
    best = float(1.0e30)
    bj = int(0)
    bu = float(0.0)
    be = int(0)
    # O(n_edges × verts) scan, no spatial cull. Per edge, the foot is the nearest point on its
    # axis (plain distance: a wider section further along the same edge must not take over a
    # node sitting in a stenosis). The edges are then compared by room at their feet, with the
    # same baked R(s, theta) the force below uses. VascularTree.project compares rooms under
    # the scanned R; the baked wall is the same or a little inside it (tube_vbd's
    # _wall_samples_inside), so the two pick the same owner unless two rooms differ by less.
    for e in range(n_edges):
        v0 = edge_vstart[e]
        nv = edge_vcount[e]
        ej = int(v0)
        eu = float(0.0)
        ed2 = float(1.0e30)
        for k in range(nv - 1):
            j = v0 + k
            a = P[j]
            ab = P[j + 1] - a
            L2 = wp.dot(ab, ab)
            u = wp.clamp(wp.dot(p - a, ab) / L2, 0.0, 1.0)
            dd = p - (a + u * ab)
            d2 = wp.dot(dd, dd)
            if d2 < ed2:
                ed2 = d2
                ej = j
                eu = u
        a = P[ej]
        foot = a + eu * (P[ej + 1] - a)
        tang = wp.normalize(Tg[ej] + eu * (Tg[ej + 1] - Tg[ej]))
        radial = (p - foot) - wp.dot(p - foot, tang) * tang
        m1 = M1[ej] - wp.dot(M1[ej], tang) * tang
        m1 = m1 / (wp.length(m1) + 1.0e-9)
        m2 = wp.cross(tang, m1)
        theta = wp.atan2(wp.dot(radial, m2), wp.dot(radial, m1))
        s = cum_s[ej] + eu * (cum_s[ej + 1] - cum_s[ej])
        # the distance each vessel's own contact rule measures: to the foot, except past an
        # open outlet (flag 1), where the wall continues as a tube and only the part across
        # the axis counts
        dist = wp.sqrt(ed2)
        if (ej == v0 and eu <= 0.0 and edge_start_junc[e] == 1) or (
                ej == v0 + nv - 2 and eu >= 1.0 and edge_end_junc[e] == 1):
            dist = wp.length(radial)
        # negative room: distance past the local wall (smaller = more inside)
        need = dist - _grid_R(R0_grid, w_field, (env * n_edges + e) * edge_cells,
                                      n_s, n_th, s / wp.max(edge_smax[e], 1.0e-9),
                                      (theta + wp.pi) / (2.0 * wp.pi))
        if need < best:
            best = need
            bj = ej
            bu = eu
            be = e
    v0 = edge_vstart[be]
    vend = v0 + edge_vcount[be] - 1
    # The flags mark each edge end: 0 the open end the wire enters through, 2 a junction, where a
    # node transits edges, 1 every other open vessel end. Past the entry end there is no
    # contact (the wire comes in from outside). Past any other open end the wall continues as a
    # straight tube along the last tangent: a scanned artery stops only where the segmentation
    # stopped, and a wire node there must still be held, not set free to swing out of the vessel.
    if edge_start_junc[be] == 0 and wp.dot(p - P[v0], Tg[v0]) < 0.0:
        return
    if edge_end_junc[be] == 0 and wp.dot(p - P[vend], Tg[vend]) > 0.0:
        return
    a = P[bj]
    foot = a + bu * (P[bj + 1] - a)
    tang = wp.normalize(Tg[bj] + bu * (Tg[bj + 1] - Tg[bj]))
    radial = (p - foot) - wp.dot(p - foot, tang) * tang
    # Past an end that is a junction the node is measured from the end point, by the same
    # distance the owner was chosen by: the space there belongs to the vessels that meet, not
    # to a tube continued past the end, so dropping the part along the tangent would give the
    # node room it does not have (it could sit in the wall of the vessel it came from).
    if (bj == v0 and bu <= 0.0 and edge_start_junc[be] == 2) or (
            bj == vend - 1 and bu >= 1.0 and edge_end_junc[be] == 2):
        radial = p - foot
    r = wp.length(radial)
    er = radial / (r + 1.0e-9)
    s = cum_s[bj] + bu * (cum_s[bj + 1] - cum_s[bj])
    i_s = wp.clamp(int(s / edge_smax[be] * float(n_s - 1) + 0.5), 0, n_s - 1)
    m1 = M1[bj] - wp.dot(M1[bj], tang) * tang
    m1 = m1 / (wp.length(m1) + 1.0e-9)
    m2 = wp.cross(tang, m1)
    theta = wp.atan2(wp.dot(radial, m2), wp.dot(radial, m1))
    th01 = (theta + wp.pi) / (2.0 * wp.pi)
    i_th = int(th01 * float(n_th) + 0.5) % n_th                    # the nearest sample
    cell = (env * n_edges + be) * edge_cells + i_s * n_th + i_th   # the load lands on this cell
    # SHARED radius: blended base R0 + HGO deformation, read between the samples
    R_eff = _grid_R(R0_grid, w_field, (env * n_edges + be) * edge_cells, n_s, n_th,
                    s / wp.max(edge_smax[be], 1.0e-9), th01)
    dwall = R_eff - (r + body_radius[bid])     # clearance from device SURFACE to wall
    if dwall < d_hat:
        bp, bpp = _barrier_dd(dwall, d_hat, kappa, mode)
        body_forces[bid] = body_forces[bid] + bp * er
        body_hessian_ll[bid] = body_hessian_ll[bid] + bpp * wp.outer(er, er)
        fn = -bp
        # Paired navigation appends two grids of the same shape: mask
        # 1 is wire, 2 catheter. Keep the combined grid for the wall solve.
        cells = R0_grid.shape[0]
        if wall_load.shape[0] == 3 * cells:
            owner = 2 if wire_mask[bid] == 2 else 1
            wp.atomic_add(wall_load, owner * cells + cell, fn)
        wp.atomic_add(wall_load, cell, fn)
        if mu_across > 0.0 or mu_along > 0.0:
            v_lin = wp.spatial_top(body_qd[bid])         # linear velocity, as above
            v_t = v_lin - wp.dot(v_lin, er) * er
            vt_mag = wp.length(v_t)
            # the wall's along-vessel direction in the contact plane: the tangent itself, except
            # on a junction end cap, where the normal is not across the axis
            t_w = tang - wp.dot(tang, er) * er
            if wp.length(t_w) < 1.0e-6:
                t_w = m1 - wp.dot(m1, er) * er
            t_w = wp.normalize(t_w)
            circ = wp.normalize(wp.cross(t_w, er))
            fiber = wp.cos(gamma_fric) * circ + wp.sin(gamma_fric) * t_w
            tdir = v_t / vt_mag if vt_mag > 1.0e-9 else circ
            ca = wp.dot(tdir, fiber)
            mu = mu_across + (mu_along - mu_across) * ca * ca
            eps_v = 1.0e-2
            denom = wp.sqrt(vt_mag * vt_mag + eps_v * eps_v)
            body_forces[bid] = body_forces[bid] - (mu * fn / denom) * v_t
            c_t = mu * fn / (denom * dt)
            ident = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
            body_hessian_ll[bid] = body_hessian_ll[bid] + c_t * (ident - wp.outer(er, er))


@wp.kernel
def accumulate_wall_load_stats(
    wall_load: wp.array(dtype=wp.float32),
    cell_area: wp.array(dtype=wp.float32),
    cells_per_env: int,
    dt: float,
    wall_load_peak: wp.array(dtype=wp.float32),
    wall_pressure_peak: wp.array(dtype=wp.float32),
    wall_load_impulse: wp.array(dtype=wp.float32),
):
    """Accumulate one converged substep into per-environment wall statistics."""
    env = wp.tid()
    offset = env * cells_per_env
    load_max = float(0.0)
    pressure_max = float(0.0)
    load_sum = float(0.0)
    for cell_index in range(cells_per_env):
        load = wp.max(wall_load[offset + cell_index], 0.0)
        area = wp.max(cell_area[offset + cell_index], 1.0e-12)
        load_max = wp.max(load_max, load)
        pressure_max = wp.max(pressure_max, load / area)
        load_sum += load
    wall_load_peak[env] = wp.max(wall_load_peak[env], load_max)
    wall_pressure_peak[env] = wp.max(wall_pressure_peak[env], pressure_max)
    wall_load_impulse[env] += load_sum * dt
