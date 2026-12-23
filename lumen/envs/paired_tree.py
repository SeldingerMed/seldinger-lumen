"""Independent hands for a guidewire inside a straight-rest catheter on a tree."""
from __future__ import annotations

import numpy as np

from lumen.catheter import CATHETERS, Catheter
from lumen.core.frame import CenterlineFrame
from lumen.core.tree import is_open_entry
from lumen.wire_data import SEGMENT_MM, device_force_n


def _bore_path(nodes, bore=None, clearance=0.):
    """Eight inscribed facets per link. Mirrored by _bow and _facet in Warp."""
    link = np.diff(nodes, axis=0)
    length = np.linalg.norm(link, axis=1, keepdims=True)
    direction = link / np.maximum(length, 1.e-12)
    # End turns estimate the outward sagitta of a circular link. Keep
    # only the common turn so isolated tip corners stay at their nodes.
    def bow(axis, neighbor):
        cosine = (axis * neighbor).sum(axis=1, keepdims=True)
        # sin(theta) / (1 + cos(theta) + 2 cos(theta/2)) = tan(theta/4).
        c = np.maximum(0., cosine)
        return (cosine * axis - neighbor) / (1 + c + np.sqrt(2 + 2 * c))

    g = np.zeros_like(direction)
    if len(g) > 1:
        left = -bow(direction[1:], direction[:-1])
        right = bow(direction[:-1], direction[1:])
        g[0], g[-1] = right[0], left[-1]
        incoming, outgoing = left[:-1], right[1:]
        denom = (incoming**2 + outgoing**2).sum(axis=1, keepdims=True)
        dot = np.maximum(0., (incoming * outgoing).sum(axis=1, keepdims=True))
        g[1:-1] = (incoming + outgoing) * np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 0)
        # At a seated opening ignore the extra turn on the free tail.
        # Fade back to the wire's own estimate as the links separate.
        if bore is not None and len(bore) > 2 and clearance > 0.:
            for opening, neighbor in ((bore[0], bore[1]), (bore[-1], bore[-2])):
                dist = np.maximum(np.linalg.norm(nodes[:-2] - opening, axis=1),
                                  np.linalg.norm(nodes[1:-1] - neighbor, axis=1))
                g[:-1] += np.maximum(0., 1 - dist[:, None] / clearance) * (right - g[:-1])
                dist = np.maximum(np.linalg.norm(nodes[2:] - opening, axis=1),
                                  np.linalg.norm(nodes[1:-1] - neighbor, axis=1))
                g[1:] += np.maximum(0., 1 - dist[:, None] / clearance) * (left - g[1:])
    # Solve the circle equation at a given fraction along the chord.
    g2 = (g * g).sum(axis=1, keepdims=True)
    u = np.arange(8) / 8
    v = 4 * u * (1 - u)
    height = length * v / (1 - g2 + np.sqrt((1 - g2)**2 + 4 * g2 * v))
    if not np.any(g):
        return nodes
    points = nodes[:-1, None] + u[:, None] * link[:, None] + height[..., None] * g[:, None]
    return np.vstack((points.reshape(-1, 3), nodes[-1]))


class _Bore:
    """Full-span certificate and a witness for the largest centre offset, in mm."""

    def __init__(self, wire, cath, clearance):
        self.offset = 0.
        self.delta = np.zeros(3)
        self.station = self.axis = 0.
        self.length = self._measure(np.asarray(wire, float), np.asarray(cath, float), clearance)

    def _record(self, stations, delta, axis):
        if len(delta):
            distances = np.linalg.norm(delta, axis=1)
            i = distances.argmax()
            if distances[i] > self.offset:
                self.offset = float(distances[i])
                self.delta = delta[i].copy()
                self.station = stations[i]
                self.axis = axis[i] if np.ndim(axis) else axis

    def _measure(self, wire, cath, clearance):
        if not (np.isfinite(wire).all() and np.isfinite(cath).all()
                and np.isfinite(clearance) and clearance >= 0.):
            return 0.
        if len(wire) < 2 or len(cath) < 2 or np.any((np.diff(wire, axis=0)**2).sum(axis=1) < 1.e-12):
            return 0.
        segments = np.diff(cath, axis=0)
        norm2 = (segments * segments).sum(axis=1)
        if np.any(norm2 < 1e-12):
            return 0.
        planes = ((cath[0], segments[0]), (cath[-1], -segments[-1]))
        count, outer = len(wire) - 1, len(cath) - 1
        wire, cath = _bore_path(wire, cath, clearance), _bore_path(cath)
        segments = np.diff(cath, axis=0)
        norm2 = (segments * segments).sum(axis=1)
        if np.any(norm2 <= 0.):
            return 0.
        # _bore_path uses a uniform number of facets per parent link,
        # either eight or (for a straight rod) one. Retain material indices.
        station = np.linspace(0., count, len(wire))
        scale = count / (len(wire) - 1)
        a, v = wire[:-1], np.diff(wire, axis=0)
        lo, hi = np.zeros(len(a)), np.ones(len(a))
        for end, (center, inward) in enumerate(planes):
            z = (wire - center) @ inward
            dz = np.diff(z)
            t = np.divide(-z[:-1], dz, out=np.zeros_like(dz), where=dz != 0)
            self._record(station[z == 0], wire[z == 0] - center, end * outer)
            crosses = (dz != 0) & (t >= 0) & (t <= 1)
            rim = a[crosses] + t[crosses, None] * v[crosses]
            self._record(station[:-1][crosses] + scale * t[crosses], rim - center, end * outer)
            lo = np.where(dz > 0, np.maximum(lo, t), lo)
            hi = np.where(dz < 0, np.minimum(hi, t), hi)
            hi[(dz == 0) & (z[:-1] < 0)] = -1
        use = hi >= lo
        left = a[use] + lo[use, None] * v[use]
        right = a[use] + hi[use, None] * v[use]
        length = np.linalg.norm(right - left, axis=1).sum()

        s = station[:-1][use]
        ends = np.column_stack((s + scale * lo[use], s + scale * hi[use]))
        # Distances to each individual catheter facet are convex along
        # a wire chord. The best common capsule therefore bounds its peak
        # from above. The nearest distances at the ends bound it from below.
        certified = False
        for _ in range(21):
            fits = True
            split = np.zeros(len(left), dtype=bool)
            for i in range(0, len(left), 256):
                batch = slice(i, i + 256)
                points = np.stack((left[batch], right[batch]), axis=1).reshape(-1, 3)
                nearest = np.full(len(points), np.inf)
                axis = np.zeros(len(points))
                residual = np.zeros_like(points)
                upper = np.full(len(points) // 2, np.inf)
                for j in range(0, len(segments), 256):
                    part = slice(j, min(j + 256, len(segments)))
                    d = points[:, None] - cath[part]
                    links = segments[part]
                    t = np.clip(np.einsum("ijk,jk->ij", d, links) / norm2[part], 0., 1.)
                    d -= t[..., None] * links
                    gap = np.einsum("ijk,ijk->ij", d, d)
                    upper = np.minimum(upper, np.maximum(gap[::2], gap[1::2]).min(axis=1))
                    rows = np.arange(len(points))
                    col = gap.argmin(axis=1)
                    better = gap[rows, col] < nearest
                    axis[better] = (j + col[better] + t[rows[better], col[better]]) * outer / len(segments)
                    residual[better] = d[rows[better], col[better]]
                    nearest = np.minimum(nearest, gap[rows, col])
                self._record(ends[batch].ravel(), residual, axis)
                upper = np.sqrt(upper)
                if not np.isfinite(upper).all():
                    return 0.
                fits &= bool((upper <= clearance).all())
                # Report within a nanometre, but certify the actual clearance
                # even if that needs finer subdivision. Never add slack.
                target = self.offset + 1.e-6
                if self.offset <= clearance:
                    target = min(clearance, target)
                split[batch] = upper > target
            # A reporting-only refinement must not revoke a proved fit.
            # Every discarded chord was already inside the clearance.
            certified |= fits
            if not split.any():
                return float(length) if self.offset <= clearance else 0.
            # Limit work on degenerate or near-tangent inputs; exhaustion
            # never certifies a fit. Allow at least the original facet count.
            if split.sum() > max(4096, len(wire)):
                break
            mid = .5 * (left[split] + right[split])
            left, right = np.vstack((left[split], mid)), np.vstack((mid, right[split]))
            s, e = ends[split].T
            m = .5 * (s + e)
            ends = np.vstack((np.column_stack((s, m)), np.column_stack((m, e))))
        return float(length) if certified and self.offset <= clearance else 0.


def shared_length(wire, cath, clearance):
    """Length between opening planes, zero for any unresolved bore conflict."""
    return _Bore(wire, cath, clearance).length


def _project_motion(motion, normals, mobility):
    """Remove separating motion without changing prescribed nodes or common drift."""
    out = motion.copy()
    response = normals * mobility[None, :, None]
    denom = (normals * response).sum(axis=(1, 2))
    mobile = denom > 0.
    normals = normals[mobile]
    response = response[mobile] / denom[mobile, None, None]
    if not len(normals):
        return out
    # This tolerance is for the motion solve, not the geometric certificate.
    tol = 64 * np.finfo(float).eps * max(1., np.abs(out).max())
    for _ in range(64):
        for normal, direction in zip(normals, response):
            out -= max(0., np.sum(out * normal)) * direction
        if (normals * out).sum(axis=(1, 2)).max() <= tol:
            return out
    # Nearly opposed constraints converge slowly. Remove their remaining
    # relative normal motion together in mass-weighted coordinates.
    scale = np.sqrt(mobility)[:, None]
    matrix = (normals * scale).reshape(len(normals), -1)
    residual = (normals * out).sum(axis=(1, 2))
    correction = np.linalg.lstsq(matrix, residual, rcond=None)[0]
    out -= scale * correction.reshape(out.shape)
    if (normals * out).sum(axis=(1, 2)).max() <= tol:
        return out
    return None


class PairedDrive:
    MIN_NODES = 10

    # Model bound per free node: one maximum hand increment per solve.
    MAX_CORRECTION_MM = .05
    spacing = SEGMENT_MM

    @staticmethod
    def resolve(catheter) -> Catheter:
        if isinstance(catheter, str):
            catheter = CATHETERS.get(catheter)
        if not isinstance(catheter, Catheter):
            raise ValueError(f"catheter must be None, one of {sorted(CATHETERS)} or a Catheter profile")
        return catheter

    def __init__(self, env, catheter: Catheter):
        self.profile = catheter
        if not 0 < env.device_radius_mm < catheter.inner_radius_mm:
            raise ValueError("wire radius must be positive and below catheter inner radius: "
                             f"wire diameter {2 * env.device_radius_mm:g} mm, "
                             f"bore {2 * catheter.inner_radius_mm:g} mm")
        if not np.isfinite(env.safety_max_pen) or env.safety_max_pen < 0:
            raise ValueError("paired navigation needs a finite, non-negative safety limit")
        if env.wire_nodes < self.MIN_NODES:
            raise ValueError("paired navigation needs at least ten wire nodes")
        if env.feed_stop_pen_mm is None or not np.isfinite(env.feed_stop_pen_mm) or env.feed_stop_pen_mm < 0:
            raise ValueError("paired navigation needs a finite non-negative feed_stop_pen_mm")

    def seed(self, env):
        # Three exposed wire segments for the shaped tip. Build the catheter
        # straight at rest, then seat it in the wire's initial pose below.
        s = self.spacing * np.arange(env.wire_nodes)
        # At an open inlet, smooth only the exposed tail to keep the
        # fixed opening on the route. Preserve the longer seating chord
        # for an internal launch with no exposed inlet behind it.
        seed = env._route_seed(s)[0]
        n = 3 if is_open_entry(env.tree, env.start_node) else 6
        axis = seed[n] - seed[0]
        if np.linalg.norm(axis) < 1.e-6:
            raise ValueError("cannot seat a catheter on a closed entry chord")
        axis /= np.linalg.norm(axis)
        seed[:n] = seed[n] + (s[:n] - s[n])[:, None] * axis
        seed = env._clamp_seed_inside_lumen(seed)
        # Keep the wire hand proximal to the catheter opening. A fixed
        # wire base inside the moving bore would pin it to the vessel.
        rest = np.zeros((len(s) - 6, 3))
        rest[:, 2] = s[:-6]
        p = self.profile
        # Model penalty in solver units/mm. The shorter activation band
        # in a tight bore needs more stiffness than the vessel barrier.
        return seed, dict(coax_d_hat=.2, coax_kappa=2.4e4, catheter_points=rest,
                          bore_friction=p.bore_friction,
                          catheter_radius=p.outer_radius_mm,
                          catheter_inner_radius=p.inner_radius_mm,
                          catheter_stretch_stiffness=p.stretch_stiffness,
                          catheter_bend_stiffness=p.bend_stiffness)

    def seat(self, env):
        sim = env.sim
        sim.solver.split_tree_loads(sim.bodies, sim.cath_bodies)
        q = sim._init_body_q
        q[sim.cath_bodies] = q[sim.bodies[3:-3]]
        sim.reset()
        dt = 5e-3 * env.substeps
        for _ in range(env.settle_steps):
            sim.step(dt=dt, substeps=env._solver_substeps(dt))
            env._contain()
            env._contain(catheter=True)
        sim._init_body_q = sim.state_0.body_q.numpy().copy()

    def reset(self, env):
        sim = env.sim
        self.ids = (sim.bodies, sim.cath_bodies)
        sim.solver.set_actuation_rail(sim.body_positions())
        sim.solver.set_actuation_rail(sim.catheter_positions(), catheter=True)
        self.feeds = [0., 0.]
        self.fed_mm = np.zeros(2)  # signed hub travel after feed and grip stops
        self.cath_turn = 0.
        path = list(env._base_path)
        if is_open_entry(env.tree, env.start_node):
            # The proximal tail can leave an open inlet. Retain at least
            # one segment of overlap instead of pulling the devices apart.
            path.insert(0, path[0] - len(sim.bodies) * self.spacing * env.route_frame.tangents[0])
        self.paths = [path, path + list(sim.body_positions()[1:4].astype(float))]
        self.tip = env.route_frame.project(sim.catheter_positions()[-1]).s
        if not self._finite(sim) or self._span(sim) < self.spacing:
            raise ValueError("cannot seat both rods within the catheter bore on this route")

    @staticmethod
    def _finite(sim):
        return np.isfinite(sim.state_0.body_q.numpy()).all() and np.isfinite(sim.state_0.body_qd.numpy()).all()

    def _span(self, sim):
        self.bore = _Bore(sim.body_positions(), sim.catheter_positions(), sim.solver.bore_clearance)
        return self.bore.length

    def _project(self, sim, idle=(False, False)):
        """Resolve post-solve contact only, never a bad starting pose."""
        limit = sim.solver.bore_clearance
        ids = sim.bodies + sim.cath_bodies
        nw = len(sim.bodies)
        start = sim.state_0.body_q.numpy()[ids, :3]
        trial = start.copy()
        mobility = sim.model.body_inv_mass.numpy()[ids].astype(float)
        mobility[[0, nw]] = 0.
        bore = self.bore
        constraints = []
        for _ in range(48):
            if not limit < bore.offset <= limit + 2 * self.MAX_CORRECTION_MM:
                return False
            # Linearize the worst contact at its material coordinates. The
            # rods respond in opposite directions in inverse mass ratio.
            weights = np.zeros(len(ids))
            for base, last, s, sign in ((0, nw, bore.station, 1.), (nw, len(ids), bore.axis, -1.)):
                i = min(int(s), last - base - 2)
                t = s - i
                weights[base+i:base+i+2] = sign * np.array([1. - t, t])
            n = weights[:, None] * bore.delta / bore.offset
            denom = weights @ (mobility * weights)
            if not denom:
                return False
            # One cell diagonal per rod, inward only. The final check
            # uses the stored float32 coordinates, without tolerance.
            cell = np.linalg.norm(np.spacing(np.abs(trial[weights != 0])).max(axis=0))
            gap = bore.offset - limit + 2 * cell
            constraints.append((n, gap - np.sum(n * (trial - start)), n * mobility[:, None] / denom))
            # At tight bends adjacent spans load opposite sides. Revisit
            # their constraints together before reconstructing both arcs.
            change = (trial - start).astype(float)
            for _ in range(8):
                for normal, depth, response in constraints:
                    change -= max(0., depth + np.sum(normal * change)) * response
            trial[:] = start + change
            if np.linalg.norm(trial - start, axis=1).max() > self.MAX_CORRECTION_MM:
                return False
            bore = _Bore(trial[:nw], trial[nw:], limit)
            if bore.length >= self.spacing:
                break
        else:
            return False

        state = sim.state_0
        q, qd = state.body_q.numpy(), state.body_qd.numpy()
        prev = sim.solver.body_q_prev
        qp = prev.numpy()
        # Cancel only *relative* separation from the axis. Translating the
        # pair together must not load either rod. Mirror the velocity edit
        # in the position history, without counting projection as motion.
        velocity = qd[ids, :3].astype(float)
        travel = start.astype(float) - qp[ids, :3]
        normals = np.stack([n for n, _, _ in constraints])
        # Quasi-static stops prescribe zero velocity, not fixed positions.
        speed = mobility.copy()
        for stopped, part in zip(idle, (slice(0, nw), slice(nw, None))):
            if stopped:
                speed[part] = 0.
                velocity[part] = 0.
        velocity = _project_motion(velocity, normals, speed)
        travel = _project_motion(travel, normals, mobility)
        if velocity is None or travel is None:
            return False
        moved = np.flatnonzero(mobility > 0.)
        bodies = np.asarray(ids)[moved]
        q[bodies, :3] = trial[moved]
        qp[bodies, :3] = trial[moved] - travel[moved]
        qd[bodies, :3] = velocity[moved]
        state.body_q.assign(q)
        state.body_qd.assign(qd)
        prev.assign(qp)
        return True

    def _rail(self, env, i, pos, guide, piece):
        # Drive only the hand. A single substep needs at most the next
        # segment. Pull back down this hand's own path, never the target.
        p = pos[0]
        path = self.paths[i]
        # Retain curvature: the actuator transports the hand's orientation
        # by the change in tangent along the rail. A two-point rail fixes
        # the orientation in world space, buckling the shaft at a bend.
        # A pull can span many short pushes. Build enough rail for its
        # arc length and commit the passed vertices only if it proceeds.
        behind = []
        distance = 0.
        keep = len(path)
        for j in range(len(path) - 1, -1, -1):
            q = path[j]
            gap = np.linalg.norm(q - (behind[-1] if behind else p))
            if gap > 0.:
                behind.append(q)
                distance += gap
            if distance <= -piece:
                keep = j
            if distance >= -piece and len(behind) >= 2:
                break
        behind.reverse()
        ahead = pos[1:4]
        if i == 1:
            axis = CenterlineFrame(guide)
            foot = axis.project(p)
            if foot.d <= env.sim.solver.bore_clearance and foot.s + self.spacing <= axis.length:
                s = foot.s + self.spacing * np.arange(1, 4)
                s = s[s <= axis.length]
                ahead = np.column_stack([np.interp(s, axis.cum_s, x) for x in guide.T])
        radius = self.profile.outer_radius_mm if i else env.device_radius_mm
        points = []
        for q in ahead:
            pr = env.tree.project(q)
            over = pr.r + radius + .1 - pr.R
            if over > 0:
                q = q - over * np.asarray(pr.e_r)
            points.append(q)
        piece = max(piece, -distance)
        env.sim.solver.set_actuation_rail(behind + [p] + points, catheter=bool(i))
        return float(piece), keep

    def _stop(self, env, i):
        vel = env.sim.state_0.body_qd
        qd = vel.numpy()
        qd[self.ids[i]] = 0
        vel.assign(qd)

    def step(self, env, action):
        a = np.asarray(action, float)
        if a.shape != (4,) or not np.isfinite(a).all() or np.any(np.abs(a) > 1):
            raise ValueError("paired action needs four finite values in [-1, 1]")
        sim = env.sim
        # Model speed limit for the heavier outer rod: take at least
        # 50 ms per control and at most 0.05 mm per integration step.
        dt = max(.05, 5e-3 * env.substeps, float(np.abs(a[::2]).max()) * env.max_insertion / 20.)
        n = max(env._solver_substeps(dt), int(np.ceil(dt / .0025)))
        feed = a[::2] * env.max_insertion / n
        turn = a[1::2] * env.max_twist / n
        peaks = np.zeros(2)
        loads = np.zeros(2)
        totals = dict(load=0., pressure=0., impulse=0., sum=0., drag=0., samples=0, elapsed=0.)
        totals.update(offset=0., trial=0.)
        conflict = False
        idle = [False, False]
        for k in range(n + 1):
            if not self._finite(sim):
                return self._failed(env, peaks, loads, totals)
            pen = np.array([env._contain(), env._contain(catheter=True)])
            peaks = np.maximum(peaks, pen)
            span = self._span(sim)
            totals["trial"] = max(totals["trial"], self.bore.offset)
            if k and not span and self._project(sim, idle):
                peaks = np.maximum(peaks, [env._contain(), env._contain(catheter=True)])
                span = self._span(sim)
            totals["offset"] = max(totals["offset"], self.bore.offset)
            if span < self.spacing:
                conflict = True
                break
            if k == n:
                break
            wire, cath = sim.body_positions().astype(float), sim.catheter_positions().astype(float)
            guide = env._route_s(wire[-1])
            axis = cath[-1] - cath[-2]
            lead = (wire[-1] - cath[-1]) @ axis / np.linalg.norm(axis)
            moves, twists = feed.copy(), turn.copy()
            keep = [0, 0]
            for i, rod in enumerate((wire, cath)):
                if peaks[i] > env.feed_stop_pen_mm:
                    moves[i] = min(0., moves[i])
                    twists[i] = 0.
                if moves[i] > 0:
                    tip = env._route_s(cath[-1], near=self.tip) if i else guide
                    if tip is None:
                        tip = self.tip if i else env._tip_s
                    stop = env.L - min(1., .5 * env.success_tol)
                    base = env.route_frame.project(rod[0]).s
                    moves[i] = min(moves[i], max(0., stop - max(tip, base)))
                    if not i:
                        # Preserve the wire's support gap even when its
                        # proximal tail has been pulled out of an open port.
                        if base == 0. and is_open_entry(env.tree, env.start_node):
                            base = min(0., (wire[0] - env.route_frame.points[0]) @ env.route_frame.tangents[0])
                        ts = env._tip_s if guide is None else guide
                        moves[i] = min(moves[i], max(0., ts - env._support_gap - base))
                    if i and (guide is None or lead < self.spacing):
                        moves[i] = 0.
                if moves[i] and env.grip_strain is not None:
                    if env._hand_strain(catheter=bool(i)) * np.sign(moves[i]) < -env.grip_strain:
                        moves[i] = 0.
                if moves[i] or twists[i]:
                    moves[i], keep[i] = self._rail(env, i, rod, wire, moves[i])
            # With the tip inside, a wire pull loses engagement. Once
            # the tip is out, it is the wire base that can leave through
            # the exit. Never block the other hand's corrective motion.
            direction = 1 if lead > 0 else -1
            if direction * (moves[0] - moves[1]) > span - self.spacing:
                if direction * moves[0] > 0:
                    moves[0] = 0.
                if direction * moves[1] < 0:
                    moves[1] = 0.
            for i in range(2):
                if env.quasi_static and np.sign(moves[i]) != self.feeds[i]:
                    self._stop(env, i)
                self.feeds[i] = np.sign(moves[i])

            sim.step(dt=dt / n, substeps=1, insertion=moves[0], twist=twists[0],
                     insertion_cath=moves[1], twist_cath=twists[1])
            totals["elapsed"] = (k + 1) * (dt / n)
            drag = float(sim.solver.bore_drag()[0])
            if not np.isfinite(drag):
                return self._failed(env, peaks, loads, totals)
            totals["drag"] += drag
            totals["samples"] += 1
            self.fed_mm += moves
            env._hub_turn += twists[0]
            self.cath_turn += twists[1]
            for i, ids in enumerate(self.ids):
                if moves[i] < 0:
                    del self.paths[i][keep[i]:]
                if moves[i]:
                    self.paths[i].append(sim.state_0.body_q.numpy()[ids[0], :3].astype(float))
                idle[i] = env.quasi_static and not moves[i] and not twists[i]
                if idle[i]:
                    self._stop(env, i)
            loads = np.maximum(loads, sim.solver.rod_loads().max(axis=1))
            env._accumulate_wall(totals)
        ts = env._route_s(sim.catheter_positions()[-1], near=self.tip)
        if ts is not None and ts <= self.tip + env._progress_cap:
            self.tip = ts
        env._step_pen = float(peaks.max())
        result = env._finish_step(float(a[1]), totals, bore_conflict=conflict)
        if result[-1].get("diverged"):
            return self._failed(env, peaks, loads, totals)
        if conflict:
            result[-1].update(bore_conflict=True, diverged=False)
        self._metrics(env, result[-1], peaks, loads, totals)
        return result

    def _failed(self, env, peaks, loads, totals):
        result = env._diverged()
        info = result[-1]
        info.update(diverged=True, bore_conflict=False, max_pen=float(peaks.max()),
                    unsafe=True, safe_success=False, wall_load_max=float(totals["load"]),
                    wall_load_sum=float(totals["sum"]), wall_pressure_max=float(totals["pressure"]),
                    wall_load_impulse=float(env._wall_load_impulse + totals["impulse"]),
                    wall_force_n=device_force_n(totals["load"]))
        self._metrics(env, info, peaks, loads, totals)
        return result

    def _metrics(self, env, info, peaks, loads, totals):
        for i, name in enumerate(("wire", "catheter")):
            info[name] = dict(max_pen=float(peaks[i]), wall_force_n=device_force_n(float(loads[i])),
                              fed_mm=float(self.fed_mm[i]),
                              hub_turn=float(self.cath_turn if i else env._hub_turn),
                              tip_mm=float(self.tip if i else env._tip_s))
        # Equal-duration solves. A stopped action can end before its first solve.
        info["wire"]["advance_force_n"] = device_force_n(totals["drag"] / max(1, totals["samples"]))
        info["wire"]["bore_offset_mm"] = totals["offset"]
        info["wire"]["trial_offset_mm"] = totals["trial"]
        info["dt_s"] = totals["elapsed"]
