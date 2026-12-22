"""Newton-based guidewire simulation with tube-intrinsic contact (doc §3.2).

The guidewire is a Newton ``add_rod`` cable (stretch + bend/twist), integrated by
the forked ``TubeVBDSolver`` (``lumen.newton.tube_vbd``) which injects the
tube-intrinsic barrier (force + Hessian) natively into VBD's per-color AVBD solve
— so contact is implicit and stable, not an external predictor force. This is the
faithful replatform of Layer 0 onto Newton (doc §3.2: a domain-specialized module
inside the engine, replacing generic device-vs-mesh collision).

Proximal-end actuation (insertion = advance the kinematic base along the centerline
arc-length, staying in the lumen through curves; rotation = spin its quaternion)
matches the continuum action space (§1.2).
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import warp as wp
import newton

from lumen.catheter import STRAIGHT, validate_bore_friction
from lumen.core.frame import CenterlineFrame
from lumen.newton.tube_vbd import TubeVBDSolver
from lumen.newton.forces import add_world_force, add_body_forces, actuate_bases
from lumen.newton.coupling import compose_radius_k, flow_drag_k


class NewtonGuidewireSim:
    def __init__(self, vessel_centerline: np.ndarray, R: float,
                 device_points: np.ndarray, radius: float = 0.2,
                 stretch_stiffness: float = 1.0e4, bend_stiffness: float = 5.0e1,
                 bend_damping: float = 1.0, density: float = 1.0,
                 kappa: float = 2.0e3, d_hat: float = 0.3,
                 barrier_mode: str = "compliant",
                 deformable_wall: bool = False, hgo_params=None,
                 mu_along: float = 0.0, mu_across: float = 0.0,
                 gamma_fric_deg: float = 40.0, lumen_field=None, flow=None,
                 clot_segment=None, clot_height: float = 1.6, clot_params=None,
                 stentriever=None, aneurysm=None, flow_diverter=None, n_envs: int = 1,
                 vbd_iterations: int = 10, device: str | None = None,
                 catheter_points=None, catheter_radius: float = STRAIGHT.outer_radius_mm,
                 catheter_stretch_stiffness: float = STRAIGHT.stretch_stiffness,
                 catheter_bend_stiffness: float = STRAIGHT.bend_stiffness,
                 couple_coaxial: bool = True, catheter_inner_radius: float = STRAIGHT.inner_radius_mm,
                 coax_kappa: float = 2.0e3, coax_d_hat: float = 0.1,
                 coax_two_way: bool = True, tree=None, route_centerline=None, *,
                 rest_points=None, bend_grade=None, bore_friction: float = 0.):
        validate_bore_friction(bore_friction)
        from lumen.hardware import configure_backend_logging, detect_device
        configure_backend_logging()
        self.device = device or detect_device()      # cuda if available, else cpu
        self.R = float(R)
        self.device_radius = float(radius)
        self.catheter_radius = float(catheter_radius) if catheter_points is not None else None
        if not np.isfinite(self.device_radius) or self.device_radius <= 0.0:
            raise ValueError("radius must be finite and positive")
        if self.catheter_radius is not None and (
            not np.isfinite(self.catheter_radius) or self.catheter_radius <= 0.0
        ):
            raise ValueError("catheter_radius must be finite and positive")
        self.kappa, self.d_hat = kappa, d_hat
        self._lumen_field = lumen_field
        self.n_envs = int(n_envs)
        # L0d.2a — optional COAXIAL microcatheter: a second rod (larger radius,
        # stiffer) sharing the lumen with the guidewire. Batched coaxial builds one
        # guidewire+catheter assembly per env in a single Newton model; per-env bodies
        # stay contiguous so contact/coupling kernels map body ids to the right wall
        # block without host synchronization in substeps.
        self.coaxial = catheter_points is not None
        if self.coaxial:
            if len(catheter_points) < 2:          # fail fast, before _add_rod's opaque error
                raise ValueError("catheter_points needs >= 2 nodes (a rod centerline)")
        self.contact_frame = CenterlineFrame(vessel_centerline)
        # Batched envs share one vessel (the contact is wire-vs-wall, never wire-vs-wire,
        # so E rods in one model are independent). For n_envs>1 the wall/clot/flow co-sim
        # runs through on-device kernels (no per-substep host round-trip); n_envs==1 keeps
        # the original host path. The lumped Windkessel (NewtonFlow) is single-env only —
        # batched flow needs the 1-D FlowField.
        self._flow_is_field = flow is not None and hasattr(flow, "set_lumen")
        if self.n_envs > 1 and flow is not None and not self._flow_is_field:
            raise NotImplementedError(
                "batched flow requires the 1-D FlowField; the lumped NewtonFlow is "
                "single-env (analytic fallback)")

        builder = newton.ModelBuilder(gravity=0.0)
        builder.default_shape_cfg.density = density

        if bend_grade is not None:
            factor, soft_mm, full_mm = (float(x) for x in bend_grade)
            if not (factor > 0.0 and 0.0 <= soft_mm < full_mm and math.isfinite(factor * full_mm)):
                raise ValueError("bend_grade must be (factor > 0, soft_mm, full_mm > soft_mm)")
        self.bend_grade = None if bend_grade is None else (factor, soft_mm, full_mm)

        def _add_rod(seed_pts, rod_radius, stretch, bend, grade=None):
            pts = [wp.vec3(*map(float, p)) for p in seed_pts]
            quats = newton.utils.create_parallel_transport_cable_quaternions(pts)
            # Newton 1.4 interprets damping as an absolute physical coefficient; Lumen's
            # public knob remains a stiffness-relative multiplier for continuity with
            # the validated pre-1.4 behavior.
            bend_damping_abs = bend_damping * bend
            bodies, joints = builder.add_rod(pts, quats, radius=rod_radius,
                                             stretch_stiffness=stretch, bend_stiffness=bend,
                                             bend_damping=bend_damping_abs,
                                             body_frame_origin="com")
            if grade is not None:
                # real wires stiffen away from the tip: each bending joint takes the tip's
                # stiffness within soft_mm of the tip, `factor` times it beyond full_mm, and a
                # straight ramp between (arc length measured along the rest shape)
                factor, soft_mm, full_mm = grade
                seg = np.linalg.norm(np.diff(np.asarray(seed_pts, float), axis=0), axis=1)
                from_tip = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])
                for j in joints:
                    d = from_tip[int(builder.joint_child[j]) - int(bodies[0])]
                    f = 1.0 + (factor - 1.0) * min(max((d - soft_mm) / (full_mm - soft_mm), 0.0), 1.0)
                    q = int(builder.joint_qd_start[j]) + 1           # the bending DOF
                    builder.joint_target_ke[q] = bend * f
                    builder.joint_target_kd[q] = bend_damping_abs * f
            builder.body_mass[bodies[0]] = 0.0       # kinematic base (proximal actuation)
            builder.body_inv_mass[bodies[0]] = 0.0
            builder.body_inertia[bodies[0]] = wp.mat33(0.0)
            builder.body_inv_inertia[bodies[0]] = wp.mat33(0.0)
            return bodies

        # One assembly per env. self.bodies stays the GUIDEWIRE so positions /
        # projection / flow are backward-compatible; the catheter rides _contact_bodies.
        self.bodies, self.bases = [], []
        self.cath_bodies, self.cath_bases = [], []
        for _ in range(self.n_envs):
            # built in its rest shape (rest_points), then laid into its starting pose below
            if rest_points is not None and len(rest_points) != len(device_points):
                raise ValueError("rest_points must have as many points as device_points")
            gw = _add_rod(device_points if rest_points is None else rest_points, radius,
                          stretch_stiffness, bend_stiffness, self.bend_grade)
            self.bodies.extend(gw)
            self.bases.append(gw[0])
            if self.coaxial:
                cath = _add_rod(catheter_points, catheter_radius,
                                catheter_stretch_stiffness, catheter_bend_stiffness)
                self.cath_bodies.extend(cath)
                self.cath_bases.append(cath[0])
        if self.n_envs <= 0:
            raise ValueError("n_envs must be > 0")
        n_bodies = len(self.bodies)
        if n_bodies % self.n_envs != 0:
            raise ValueError(
                f"bodies length ({n_bodies}) must be evenly divisible by n_envs ({self.n_envs}) "
                "when computing n_per_env (integer division would cause incorrect env indexing)"
            )
        self.n_per_env = n_bodies // self.n_envs   # add_rod: N+1 points -> N bodies
        self.n_cath_per_env = 0
        self.n_per_env_contact = self.n_per_env
        if self.coaxial:
            n_cath_bodies = len(self.cath_bodies)
            if n_cath_bodies % self.n_envs != 0:
                raise ValueError("catheter bodies length must be evenly divisible by n_envs")
            self.n_cath_per_env = n_cath_bodies // self.n_envs
            self.n_per_env_contact = self.n_per_env + self.n_cath_per_env
        self.base = self.bases[0]
        self._contact_bodies = self.bodies + self.cath_bodies   # both rods hit the wall
        if self.coaxial:
            # the guidewire and catheter are coupled by the radial constraint (L0d.2b),
            # NOT by capsule contact — disable Newton body-body collision between the two
            # rods so the catheter slides freely over the guidewire (else it drags it).
            shape_of: dict[int, list[int]] = {}
            for s, bod in enumerate(builder.shape_body):
                shape_of.setdefault(int(bod), []).append(s)
            gw_shapes = [s for bod in self.bodies for s in shape_of.get(bod, [])]
            cath_shapes = [s for bod in self.cath_bodies for s in shape_of.get(bod, [])]
            for sa in gw_shapes:
                for sb in cath_shapes:
                    builder.add_shape_collision_filter_pair(sa, sb)
        builder.color()
        self.model = builder.finalize(device=self.device)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="SolverVBD damping behavior changed.*",
                                    category=UserWarning)
            self.solver = TubeVBDSolver(self.model, iterations=vbd_iterations)
        self.tree = tree
        self._tree_flow_is_field = tree is not None and flow is not None and self._flow_is_field
        body_radii = np.zeros(self.model.body_count, dtype=np.float32)
        body_radii[np.asarray(self.bodies, dtype=np.int32)] = self.device_radius
        if self.coaxial:
            body_radii[np.asarray(self.cath_bodies, dtype=np.int32)] = self.catheter_radius
        if tree is not None:                          # multi-edge vascular tree (batched contact)
            # the tree uses each edge's own lumen field for the base R0; a sim-level
            # lumen_field doesn't apply. FlowField is supported through env×edge graph
            # blocks; clot remains blocked until callers can specify per-edge clot spans.
            if lumen_field is not None:
                raise NotImplementedError("tree contact takes R0 from each edge's lumen "
                                          "field; a sim-level lumen_field doesn't apply")
            if flow is not None and not self._flow_is_field:
                raise NotImplementedError("tree flow requires the 1-D FlowField edge-graph path")
            if clot_segment is not None:
                raise NotImplementedError(
                    "edge-aware tree clot coupling is not wired yet: clot_segment is a "
                    "single route-centered range; tree clots need per-edge graph spans")
            n_per_env_contact = self.n_per_env_contact
            self.solver.set_tree_contact(tree, self._contact_bodies, kappa=kappa, d_hat=d_hat,
                                         barrier_mode=barrier_mode, mu_along=mu_along,
                                         mu_across=mu_across, gamma_fric_deg=gamma_fric_deg,
                                         actuation_centerline=route_centerline,
                                         deformable_wall=deformable_wall, hgo_params=hgo_params,
                                         n_envs=self.n_envs, n_per_env=n_per_env_contact,
                                         body_radii=body_radii)
        else:
            n_per_env_contact = self.n_per_env_contact
            self.solver.set_tube_contact(vessel_centerline, R, self._contact_bodies,
                                         kappa=kappa, d_hat=d_hat,
                                         barrier_mode=barrier_mode,
                                         deformable_wall=deformable_wall,
                                         hgo_params=hgo_params, mu_along=mu_along,
                                         mu_across=mu_across, gamma_fric_deg=gamma_fric_deg,
                                         lumen_field=lumen_field,
                                         n_envs=self.n_envs, n_per_env=n_per_env_contact,
                                         body_radii=body_radii)
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.contacts = self.model.contacts()
        self.body_ids = wp.array(np.array(self._contact_bodies, dtype=np.int32),  # forces on both rods
                                 dtype=wp.int32, device=self.device)
        if not (self.coaxial and couple_coaxial):
            self._guidewire_body_ids = wp.array(np.array(self.bodies, dtype=np.int32),
                                                dtype=wp.int32, device=self.device)
        # cache wall s-grid for aneurysm interp (fixed per sim; avoids recompute in hot path)
        w = getattr(self.solver, "_wall", None)
        self._s_grid = np.linspace(0.0, w.s_max, w.n_s) if w is not None else None
        tw = getattr(self.solver, "_tree_wall", None)
        self._tree_edge_lengths = (
            np.array([edge.frame.length for edge in tree.edges], dtype=float)
            if tree is not None else None
        )
        self._tree_base_R0 = tw._R0_base.copy() if tw is not None else None
        # on-device base actuation (no per-substep body_q host round-trip), one per env
        self._base_ids = wp.array(np.array(self.bases, dtype=np.int32), dtype=wp.int32,
                                  device=self.device)
        self._ins_arr = wp.zeros(self.n_envs, dtype=wp.float32, device=self.device)
        self._tw_arr = wp.zeros(self.n_envs, dtype=wp.float32, device=self.device)
        if self.coaxial:                              # independent catheter proximal actuation
            self._cath_base_ids = wp.array(np.array(self.cath_bases, dtype=np.int32),
                                           dtype=wp.int32, device=self.device)
            self._cath_ins_arr = wp.zeros(self.n_envs, dtype=wp.float32, device=self.device)
            self._cath_tw_arr = wp.zeros(self.n_envs, dtype=wp.float32, device=self.device)
            if couple_coaxial:                        # gw rides inside the catheter lumen (L0d.2b)
                # forward the gw radius so the coupling keeps the gw SURFACE (not just its
                # centre) inside the catheter inner lumen (the barrier limit is
                # catheter_inner_radius − gw radius; the solver rejects an impossible fit).
                self.solver.set_coaxial_coupling(self.bodies, self.cath_bodies,
                                                 catheter_inner_radius, kappa=coax_kappa,
                                                 d_hat=coax_d_hat, two_way=coax_two_way,
                                                 bore_friction=bore_friction,
                                                 gw_radius=radius, n_envs=self.n_envs,
                                                 n_gw_per_env=self.n_per_env,
                                                 n_cath_per_env=self.n_cath_per_env,
                                                 n_assembly_per_env=self.n_per_env_contact)
                self._guidewire_body_ids = self.solver._coax_gw_ids
        self.flow = flow                 # optional NewtonFlow (lumped) or FlowField (1-D)
        if self._flow_is_field:
            # Bind the FlowField to this sim's batch/device. Its device arrays are
            # sized to n_envs, so a FlowField must not be shared across sims with
            # different shapes — refuse to rebind an already-used or conflicting one.
            if getattr(flow, "_P_d", None) is not None:
                raise ValueError("this FlowField is already bound to a sim (device "
                                 "arrays allocated); use one FlowField per NewtonGuidewireSim")
            if getattr(flow, "n_envs", 1) not in (1, self.n_envs):
                raise ValueError(f"FlowField.n_envs ({flow.n_envs}) conflicts with sim "
                                 f"n_envs ({self.n_envs})")
            if getattr(flow, "device", "cpu") not in ("cpu", self.device):
                raise ValueError(f"FlowField.device ({flow.device}) conflicts with sim "
                                 f"device ({self.device})")
            flow.n_envs = self.n_envs
            flow.device = self.device
        # optional finite-extent deformable clot (shares the wall's s,θ grid)
        self.clot = None
        if clot_segment is not None:
            from lumen.newton.clot import ClotField
            w = self.solver._wall
            self.clot = ClotField(s_max=w.s_max, n_s=w.n_s, n_th=w.n_th, R_base=R,
                                  s0=clot_segment[0], s1=clot_segment[1],
                                  height=clot_height, params=clot_params,
                                  n_envs=self.n_envs, device=self.device)
        self.stentriever = stentriever   # optional device for clot retrieval
        if self.n_envs > 1 and self.stentriever is not None:
            if self.clot is None:
                raise ValueError("stentriever requires clot_segment so it has a clot to retrieve")
            if not self._flow_is_field:
                raise NotImplementedError(
                    "batched stent-retriever retrieval requires the 1-D FlowField coupling path")
            if isinstance(self.stentriever, (list, tuple)) and len(self.stentriever) != self.n_envs:
                raise ValueError("batched stentriever list length must match n_envs")
        # optional saccular aneurysm + flow diverter. Needs the 1-D FlowField, which
        # supplies the pressure P(s_neck) that drives each sac. Batched sims keep one
        # AneurysmSac per env and read the matching env's pressure block from the
        # batched FlowField snapshot after every device-side flow solve.
        self.aneurysm = aneurysm
        self.flow_diverter = flow_diverter
        self.aneurysm_sac = None
        if aneurysm is not None:
            if not self._flow_is_field:
                raise NotImplementedError("an aneurysm needs the 1-D FlowField (it reads "
                                          "the neck pressure P(s)); pass flow=FlowField(...)")
            s_max = self.solver._wall.s_max
            from lumen.newton.aneurysm import AneurysmSac
            self.aneurysms = self._per_env_objects(aneurysm, "aneurysm")
            self.flow_diverters = self._per_env_objects(flow_diverter, "flow_diverter",
                                                        allow_none=True)
            for an in self.aneurysms:
                if not (0.0 <= an.s_neck <= s_max):    # else np.interp silently clamps
                    raise ValueError(f"aneurysm s_neck ({an.s_neck}) is outside the "
                                     f"vessel arc-length [0, {s_max:.1f}]")
            if flow is None:
                raise ValueError("flow is required for aneurysm flow diversion")
            self.aneurysm_sacs = [AneurysmSac(an, visc=flow.p.visc) for an in self.aneurysms]
            self.aneurysm_sac = self.aneurysm_sacs[0]  # backward-compatible single-env handle
        elif flow_diverter is not None:
            raise ValueError("flow_diverter set without an aneurysm to divert from")
        else:
            self.aneurysms = []
            self.flow_diverters = []
            self.aneurysm_sacs = []
        # batched on-device coupling scratch (n_envs>1): node drag arrays + zero occ.
        # Tree FlowField uses an edge-aware host path because its wall blocks are
        # env×edge, not one linear _wall centerline.
        self._use_device_coupling = (self.tree is None and self.n_envs > 1
                                     and (self.clot is not None or self._flow_is_field))
        if self._use_device_coupling:
            w = self.solver._wall
            n_node = self.n_per_env * self.n_envs
            self._snodes_d = wp.zeros(n_node, dtype=wp.float32, device=self.device)
            self._tang_d = wp.zeros(n_node, dtype=wp.vec3, device=self.device)
            self._zero_occ_d = wp.zeros(self.n_envs * w.n_s, dtype=wp.float32,
                                        device=self.device)
        if rest_points is not None:
            # the rod was built in its REST shape (a straight wire with its shaped tip); now lay it
            # in its starting pose. Building it in the pose would make the pose its rest shape:
            # a wire laid along a curving vessel would then keep that curve as it advances.
            q = self.state_0.body_q.numpy()
            pts = [wp.vec3(*map(float, p)) for p in np.asarray(device_points, float)]
            quats = newton.utils.create_parallel_transport_cable_quaternions(pts)
            mids = 0.5 * (np.asarray(device_points, float)[1:] + np.asarray(device_points, float)[:-1])
            per = len(mids)
            for e in range(self.n_envs):
                for k in range(per):
                    b = self.bodies[e * per + k]
                    q[b, :3] = mids[k]
                    q[b, 3:7] = np.asarray(quats[k], float)
            self.state_0.body_q.assign(q)
            self.state_1.body_q.assign(q)
            if getattr(self.solver, "body_q_prev", None) is not None:
                self.solver.body_q_prev.assign(q)
        # snapshot for fast reset (avoid rebuilding the model/solver each episode)
        self._init_body_q = self.state_0.body_q.numpy().copy()

    def _per_env_objects(self, value, name: str, allow_none: bool = False):
        """Return one object per env; scalars broadcast, explicit sequences must match.

        The objects are config/state holders, not numeric arrays. Strings are treated as
        scalars for the generic helper even though current callers pass dataclasses.
        """
        if value is None:
            if allow_none:
                return [None] * self.n_envs
            raise ValueError(f"{name} is required")
        if isinstance(value, (list, tuple, np.ndarray)):
            if len(value) != self.n_envs:
                raise ValueError(f"{name} length ({len(value)}) must match n_envs ({self.n_envs})")
            if not allow_none and any(v is None for v in value):
                raise ValueError(f"{name} entries cannot be None")
            return list(value)
        return [value for _ in range(self.n_envs)]

    def reset(self):
        """Restore the initial state cheaply (no model/solver rebuild) — for RL."""
        self.solver.reset_wall_load_stats()
        dev = self.device
        self.state_0.body_q = wp.array(self._init_body_q.copy(), dtype=wp.transform, device=dev)
        self.state_1.body_q = wp.array(self._init_body_q.copy(), dtype=wp.transform, device=dev)
        self.state_0.body_qd.zero_()
        self.state_1.body_qd.zero_()
        self.solver.body_q_prev = wp.array(self._init_body_q.copy(), dtype=wp.transform, device=dev)
        if self.flow is not None and hasattr(self.flow, "reset"):
            self.flow.reset()
        w = getattr(self.solver, "_wall", None)
        if w is not None:
            w.reset()
        tw = getattr(self.solver, "_tree_wall", None)        # tree path: clear wall deformation + load
        if tw is not None:
            tw.reset()
        if self.clot is not None:
            self.clot.o0_env[:] = self.clot._initial_o0_env
            self.clot.o_env[:] = self.clot.o0_env
            self.clot.D_env[:] = 0.0
            self.clot.mask_env[:] = self.clot.o0_env > 1e-6
            self.clot.retrieved_env[:] = 0.0
            self.clot._sync_public_from_env(0)
            self.clot.sync_to_device()
        if self.aneurysm_sac is not None:
            self.aneurysm_sac.reset()
        for sac in self.aneurysm_sacs:
            sac.reset()

    def _actuate(self, base_ids, ins_arr, tw_arr, insertion, twist, n, rail=None):
        """Centerline-following insertion/twist of `n` kinematic bases (one per env, or
        the single catheter base). Scalars broadcast; arrays are per-env RL actions."""
        ins = np.broadcast_to(np.asarray(insertion, np.float32), (n,))
        tw = np.broadcast_to(np.asarray(twist, np.float32), (n,))
        if not ins.any() and not tw.any():
            return
        ins_arr.assign(np.ascontiguousarray(ins))
        tw_arr.assign(np.ascontiguousarray(tw))
        sv = self.solver
        if rail is None:
            rail = (sv._tube_P, sv._tube_Tg, sv._tube_cum_s, sv._tube_M, sv._tube_s_max)
        wp.launch(actuate_bases, dim=n,
                  inputs=[base_ids, ins_arr, tw_arr, *rail],
                  outputs=[self.state_0.body_q], device=self.device)

    def _actuate_base(self, insertion, twist):
        if self.coaxial:
            self.solver.before_actuation(self.state_0)
        # translate/rotate each guidewire kinematic base along the centerline (#23)
        self._actuate(self._base_ids, self._ins_arr, self._tw_arr, insertion, twist, self.n_envs)

    def _actuate_catheter(self, insertion, twist):
        self._actuate(self._cath_base_ids, self._cath_ins_arr, self._cath_tw_arr,
                      insertion, twist, self.n_envs, getattr(self.solver, "_cath_rail", None))

    def step(self, dt: float = 2.5e-2, substeps: int = 5,
             insertion: float | np.ndarray = 0.0, twist: float | np.ndarray = 0.0,
             preload=(0.0, 0.0, 0.0), aspiration: float | np.ndarray = 0.0,
             insertion_cath: float | np.ndarray = 0.0,
             twist_cath: float | np.ndarray = 0.0):
        """Advance the simulation by `dt` total, as `substeps` sub-steps of
        `dt/substeps` each (the standard substep convention).

        `aspiration` accepts a scalar (broadcast to all environments) or an array
        matching `n_envs` for per-environment suction.

        `insertion_cath`/`twist_cath` independently actuate the coaxial microcatheter
        (ignored when there is no catheter)."""
        self.solver.reset_wall_load_stats()
        sub_dt = dt / substeps
        if self.flow is not None:
            # Always write the command so a zero scalar/array clears any prior
            # nonzero suction; truthiness is also ambiguous for per-env arrays.
            self.flow.aspiration = aspiration        # scalar or per-env suction command
        if self._use_device_coupling:                # n_envs>1 with clot/flow: on-device
            self._step_device(sub_dt, substeps, insertion, twist, preload,
                              insertion_cath, twist_cath)
            return
        if self._tree_flow_is_field:
            self._step_tree_host(sub_dt, substeps, insertion, twist, preload,
                                 insertion_cath, twist_cath)
            return
        self._step_host(sub_dt, substeps, insertion, twist, preload, aspiration, dt,
                        insertion_cath, twist_cath)

    def _tree_flow_geometry(self):
        """Project guidewire nodes onto tree edges for edge-aware flow drag."""
        pos = self.state_0.body_q.numpy()[self.bodies, :3].reshape(
            self.n_envs, self.n_per_env, 3)
        if pos.shape[1] < 2:
            tang = np.zeros_like(pos)
            tang[..., 2] = 1.0
        else:
            tang = np.zeros_like(pos)
            tang[:, 1:-1] = pos[:, 2:] - pos[:, :-2]
            tang[:, 0] = pos[:, 1] - pos[:, 0]
            tang[:, -1] = pos[:, -1] - pos[:, -2]
            tang /= (np.linalg.norm(tang, axis=2, keepdims=True) + 1e-12)
        edge, s = self.tree.project_edge_s(pos)
        return edge, s, tang

    def _tree_radius_blocks(self, pulse: float):
        """Return θ-averaged open radius blocks shaped [env, edge, s]."""
        wall = self.solver._tree_wall
        n_edges = self.solver._tree_n_edges
        n_s, n_th = wall.n_s, wall.n_th
        # Updating through WallField keeps the cell area used by HGO in phase with
        # the pulsatile radius; contact and deformation still read this same field.
        wall.set_pulse(pulse)
        r = wall.r0_field.numpy().reshape(self.n_envs, n_edges, n_s, n_th)
        w = wall.w_field.numpy().reshape(self.n_envs, n_edges, n_s, n_th)
        return (r + w).mean(axis=3)
    def _step_tree_host(self, sub_dt, substeps, insertion, twist, preload,
                        insertion_cath: float | np.ndarray = 0.0,
                        twist_cath: float | np.ndarray = 0.0):
        """Edge-aware vascular-tree flow coupling.

        Tree contact/wall deformation remains in the tree barrier. Flow receives
        env×edge radius blocks and drag is sampled by each node's projected edge+s,
        avoiding the old single-centerline fallback that #55 rejected.
        """
        assert self.flow is not None
        edge, s_nodes, tang = self._tree_flow_geometry()
        tip_edge = edge[:, -1]
        tip_s = s_nodes[:, -1]
        for _ in range(substeps):
            self.state_0.clear_forces()
            self._actuate_base(np.asarray(insertion, np.float32) / substeps,
                               np.asarray(twist, np.float32) / substeps)
            if self.coaxial:
                self._actuate_catheter(np.asarray(insertion_cath, np.float32) / substeps,
                                       np.asarray(twist_cath, np.float32) / substeps)
            if any(preload):
                wp.launch(add_world_force, dim=self.body_ids.shape[0],
                          inputs=[self.body_ids, float(preload[0]), float(preload[1]),
                                  float(preload[2]), 1],
                          outputs=[self.state_0.body_f], device=self.device)
            self.flow.advance(sub_dt)
            radii = self._tree_radius_blocks(self.flow.pulse_factor())
            self.flow.set_tree_lumen(radii, self._tree_edge_lengths)
            self.flow.set_tree_tips(tip_edge, tip_s)
            self.flow.solve_tree()
            drag = self.flow.drag_at_tree(
                np.repeat(np.arange(self.n_envs), self.n_per_env),
                edge.reshape(-1), s_nodes.reshape(-1),
            ).reshape(self.n_envs, self.n_per_env)
            dvecs = wp.array((drag[:, :, None] * tang).reshape(-1, 3).astype(np.float32),
                             dtype=wp.vec3, device=self.device)
            wp.launch(add_body_forces, dim=self._guidewire_body_ids.shape[0],
                      inputs=[self._guidewire_body_ids, dvecs, 1],
                      outputs=[self.state_0.body_f], device=self.device)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, sub_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def _step_device(self, sub_dt, substeps, insertion, twist, preload,
                     insertion_cath: float | np.ndarray = 0.0,
                     twist_cath: float | np.ndarray = 0.0):
        """Batched per-substep co-sim entirely on device (no host round-trip):
        compose R0 (pulse − clot occlusion) -> flow solve -> local drag -> contact
        solve -> clot update. Each env reads/writes its own wall/clot/flow block."""
        wall = self.solver._wall
        n_s, n_th, s_max, ncell = wall.n_s, wall.n_th, wall.s_max, wall.n_cells
        field_flow = self._flow_is_field
        if field_flow:                               # per-step host prep for local drag
            pos = self.state_0.body_q.numpy()[self.bodies, :3].reshape(
                self.n_envs, self.n_per_env, 3)
            tang = np.zeros_like(pos)
            tang[:, 1:-1] = pos[:, 2:] - pos[:, :-2]
            tang[:, 0] = pos[:, 1] - pos[:, 0]
            tang[:, -1] = pos[:, -1] - pos[:, -2]
            tang /= (np.linalg.norm(tang, axis=2, keepdims=True) + 1e-12)
            s_nodes = self.contact_frame.project_s(pos.reshape(-1, 3))   # vectorized
            self._tang_d.assign(np.ascontiguousarray(tang.reshape(-1, 3).astype(np.float32)))
            self._snodes_d.assign(s_nodes.astype(np.float32))
            self.flow.set_tips(s_nodes, s_max, n_s)
        occ_arr = self.clot.o_d if self.clot is not None else self._zero_occ_d
        for _ in range(substeps):
            self.state_0.clear_forces()
            self._actuate_base(np.asarray(insertion, np.float32) / substeps,
                               np.asarray(twist, np.float32) / substeps)
            if self.coaxial:
                self._actuate_catheter(np.asarray(insertion_cath, np.float32) / substeps,
                                       np.asarray(twist_cath, np.float32) / substeps)
            if any(preload):
                wp.launch(add_world_force, dim=self.body_ids.shape[0],
                          inputs=[self.body_ids, float(preload[0]), float(preload[1]),
                                  float(preload[2]), 1],
                          outputs=[self.state_0.body_f], device=self.device)
            if self.flow is not None:
                self.flow.advance(sub_dt)
            pulse = self.flow.pulse_factor() if self.flow is not None else 1.0
            if self.flow is not None:
                wall.set_pulse(pulse)
            wp.launch(compose_radius_k, dim=self.n_envs * ncell,
                      inputs=[wall._R0_base_d, occ_arr, float(pulse), n_s, n_th],
                      outputs=[wall.r0_field, wall.clot_mask_field], device=self.device)
            if field_flow:
                self.flow.solve_device(wall.r0_field, n_s, n_th, s_max)
                if self.aneurysm_sacs:
                    # Synchronize the just-solved batched pressure field to host and
                    # update each env's independent 0-D sac from its own P(s_neck) and
                    # flow-diverter coverage. This preserves the device-side FlowField
                    # solve while avoiding cross-env host state bleed-through.
                    P_env = self.flow._P_d.numpy().reshape(self.n_envs, n_s)
                    s_grid = self._s_grid if self._s_grid is not None else np.linspace(0.0, s_max, n_s)
                    for env, (an, sac, fd) in enumerate(zip(self.aneurysms,
                                                           self.aneurysm_sacs,
                                                           self.flow_diverters)):
                        P_neck = float(np.interp(an.s_neck, s_grid, P_env[env]))
                        div = fd.diversion(an) if fd is not None else 0.0
                        sac.update(P_neck, sub_dt, diversion=div)
                wp.launch(flow_drag_k, dim=self.n_envs * self.n_per_env,
                          inputs=[self._snodes_d, self._tang_d, self.body_ids,
                                  self.flow._v_d, self.n_per_env, n_s, float(s_max),
                                  float(self.flow.p.drag_coeff)],
                          outputs=[self.state_0.body_f], device=self.device)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, sub_dt)
            if self.clot is not None:
                self.clot.update_device(wall.wall_load, sub_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0
        self._retrieve_batched_if_needed(insertion, dt=sub_dt * substeps)

    def _retrieve_batched_if_needed(self, insertion, dt: float) -> None:
        if self.stentriever is None or self.clot is None:
            return
        ins = np.broadcast_to(np.asarray(insertion, dtype=float), (self.n_envs,))
        if not np.any(ins < 0.0):
            return
        self.clot.sync_from_device()
        stents = (self.stentriever if isinstance(self.stentriever, (list, tuple))
                  else [self.stentriever] * self.n_envs)
        engagement = np.array([
            st.engagement_strength_for_mask(self.clot.s_grid, self.clot.mask_env[e])
            for e, st in enumerate(stents)
        ], dtype=float)
        aspiration = np.clip(
            np.broadcast_to(
                np.asarray(self.flow.aspiration if self.flow is not None else 0.0, dtype=np.float32),
                (self.n_envs,),
            ),
            0.0, 1.0,
        )
        wall = self.solver._wall
        if self._flow_is_field and self.flow is not None and getattr(self.flow, "_P_d", None) is not None:
            P = self.flow._P_d.numpy().reshape(self.n_envs, wall.n_s)
            s_flow = np.linspace(0.0, wall.s_max, wall.n_s)
            for e in range(self.n_envs):
                mask = self.clot.mask_env[e]
                if not mask.any():
                    continue
                clot_s = self.clot.s_grid[mask]
                P_prox = float(np.interp(clot_s[0], s_flow, P[e]))
                P_dist = float(np.interp(clot_s[-1], s_flow, P[e]))
                r_open = np.maximum(self.R - self.clot.o_env[e, mask], self.flow.p.R_floor)
                A_clot = np.pi * float(np.mean(r_open)) ** 2
                aspiration[e] += (P_dist - P_prox) * A_clot
        self.last_retrieval = self.clot.retrieve_batched(-ins, engagement, aspiration, dt)

    def _step_host(self, sub_dt, substeps, insertion, twist, preload, aspiration, dt,
                   insertion_cath: float | np.ndarray = 0.0,
                   twist_cath: float | np.ndarray = 0.0):
        """Host-side co-sim path for single-env or batched sims without device flow/clot."""
        # flow drag acts along the (slowly-varying) device tangents — compute once/step
        tang = None
        s_nodes = None
        if self.flow is not None:
            pos = self.state_0.body_q.numpy()[self.bodies, :3]
            tang = np.zeros_like(pos)
            tang[1:-1] = pos[2:] - pos[:-2]
            tang[0] = pos[1] - pos[0]
            tang[-1] = pos[-1] - pos[-2]
            tang /= (np.linalg.norm(tang, axis=1, keepdims=True) + 1e-12)
            if self._flow_is_field:                  # device-node arc-lengths for local v(s)
                s_nodes = np.array([self.contact_frame.project(p).s for p in pos])
                if self.coaxial and len(self.cath_bodies):
                    cath_pos = self.state_0.body_q.numpy()[self.cath_bodies, :3]
                    cath_s = np.array([self.contact_frame.project(p).s for p in cath_pos])
                    self.flow.set_tip(float(cath_s.max()))   # aspiration point = catheter tip
                else:
                    self.flow.set_tip(float(s_nodes.max()))   # no catheter: deepest wire node
        for _ in range(substeps):
            self.state_0.clear_forces()
            self._actuate_base(np.asarray(insertion, np.float32) / substeps,
                               np.asarray(twist, np.float32) / substeps)
            if self.coaxial:                          # independent microcatheter actuation
                self._actuate_catheter(insertion_cath / substeps, twist_cath / substeps)
            if any(preload):
                wp.launch(add_world_force, dim=self.body_ids.shape[0],
                          inputs=[self.body_ids, float(preload[0]), float(preload[1]),
                                  float(preload[2]), 1],
                          outputs=[self.state_0.body_f], device=self.device)
            wall = getattr(self.solver, "_wall", None)
            if self.flow is not None:
                self.flow.advance(sub_dt)
            # compose the shared effective base radius R0(s,θ,t) = R0_base × pulse −
            # clot occlusion, which the contact kernel reads (+ wall w). M1: pulse
            # modulates the *vessel* wall only, NOT the clot (a clot is incompressible
            # tissue — it doesn't breathe with the cardiac cycle).
            if wall is not None and (self.flow is not None or self.clot is not None):
                pulse = self.flow.pulse_factor() if self.flow is not None else 1.0
                wall.set_pulse(pulse)
                base = wall._R0_base * np.float32(pulse)
                if self.clot is not None:
                    occ = self.clot.occlusion_grid().astype(np.float32)
                    base = base - occ
                    wall.set_clot_mask(occ)              # H1: clot bears its own load
                    wall.r0_field.assign(base.astype(np.float32))
            if self.flow is not None:
                if self._flow_is_field:
                    # network, solve P(s)/v(s), then drag each node by its LOCAL v(s).
                    r_open_s = base.reshape(wall.n_s, wall.n_th).mean(axis=1)
                    self.flow.set_lumen(r_open_s, wall.s_max)
                    self.flow.solve()
                    if self.aneurysm_sac is not None:    # drive the sac from P(s_neck)
                        # Host path is only for n_envs==1 (see _use_device_coupling which requires n>1
                        # for field flow); n>1 aneurysms go through the batched _step_device path.
                        # The [0] indexing and singular handle are for single-env + backward compat.
                        an = self.aneurysms[0]
                        fd = self.flow_diverters[0]
                        P_neck = float(np.interp(an.s_neck, self.flow.s_grid,
                                                 self.flow.pressure_field()))
                        div = fd.diversion(an) if fd is not None else 0.0
                        self.aneurysm_sac.update(P_neck, sub_dt, diversion=div)
                    drag = self.flow.drag_at(s_nodes)[:, None]
                else:
                    drag = self.flow.drag_per_unit_tangent()
                dvecs = wp.array((drag * tang).astype(np.float32),
                                 dtype=wp.vec3, device=self.device)
                wp.launch(add_body_forces, dim=self._guidewire_body_ids.shape[0],
                          inputs=[self._guidewire_body_ids, dvecs, 1],
                          outputs=[self.state_0.body_f], device=self.device)
            self.solver.step(self.state_0, self.state_1, self.control,
                             self.contacts, sub_dt)
            if self.clot is not None:                # clot deforms/damages from contact load
                occ = self.clot.update(wall.wall_load.numpy(), sub_dt)
                if self.flow is not None and not self._flow_is_field:
                    self.flow.occlusion = occ        # lumped model: feed the scalar blockage
            self.state_0, self.state_1 = self.state_1, self.state_0
        # stent-retriever: on retraction, drag the clot proximally (retrieve/slip/fragment)
        if self.stentriever is not None and self.clot is not None and insertion < 0.0:
            if self._flow_is_field and self.clot.mask.any():
                # mobilising force = retrograde pressure gradient the aspiration sink
                # builds across the clot (real hemodynamics), plus any direct command.
                sc = self.clot.s_grid[self.clot.mask]
                asp = aspiration + self.flow.clot_mobilizing_force(float(sc[0]), float(sc[-1]))
            else:
                asp = aspiration + (self.flow.aspiration if self.flow is not None else 0.0)
            self.last_retrieval = self.clot.retrieve(
                -insertion, self.stentriever.engagement_strength(self.clot), asp, dt)

    def body_positions(self) -> np.ndarray:
        return self.state_0.body_q.numpy()[self.bodies, :3]      # the GUIDEWIRE (backward-compat)

    def body_quaternions(self) -> np.ndarray:
        """Guidewire body orientations as ``(x, y, z, w)`` quaternions."""
        return self.state_0.body_q.numpy()[self.bodies, 3:7]

    def catheter_positions(self) -> np.ndarray:
        """Microcatheter node positions (empty if no coaxial catheter)."""
        return self.state_0.body_q.numpy()[self.cath_bodies, :3]

    def env_positions(self) -> np.ndarray:
        """Device-node positions per env, shape (n_envs, n_per_env, 3)."""
        return self.body_positions().reshape(self.n_envs, self.n_per_env, 3)

    def node_radii(self) -> np.ndarray:
        # for a tree, radius is measured against the nearest edge (junction-aware)
        proj = self.tree.project if self.tree is not None else self.contact_frame.project
        return np.array([proj(p).r for p in self.body_positions()])
    def surface_penetration(self) -> np.ndarray:
        """Return non-negative wall overlap for each guidewire centerline node.

        The returned quantity is a geometric surface-overlap proxy in the solver's
        length units, not a calibrated injury or force estimate.
        """
        positions = self.body_positions()
        if self.tree is not None:
            projections = [self.tree.project(p) for p in positions]
            return np.maximum(
                0.0,
                np.asarray([float(pr.r) for pr in projections]) + self.device_radius
                - np.asarray([float(pr.R) for pr in projections]),
            )
        projections = [self.contact_frame.project(p) for p in positions]
        if self._lumen_field is None:
            wall_radii = np.full(len(projections), self.R, dtype=float)
        else:
            wall_radii = np.asarray([
                float(self._lumen_field.eval(float(pr.s), float(pr.theta)))
                for pr in projections
            ])
        return np.maximum(
            0.0,
            np.asarray([float(pr.r) for pr in projections]) + self.device_radius - wall_radii,
        )

    def wall_load_grid(self) -> np.ndarray:
        """Return the latest converged substep's native barrier load grid.

        The grid is in simulator units and is diagnostic state for the latest
        substep. ``wall_load_max()``, ``wall_pressure_max()``, and
        ``wall_load_impulse()`` accumulate over the complete public ``step()``.
        SI calibration requires matched device/anatomy data outside this open core.
        """
        attr = "_tree_wall_load" if self.tree is not None else "_tube_wall_load"
        load = getattr(self.solver, attr, None)
        if load is None:
            return np.zeros(0, dtype=float)
        return np.asarray(load.numpy(), dtype=float).copy()

    def wall_load_max(self) -> float:
        """Return the peak native wall load over the complete public step."""
        load = self.solver.wall_load_peak()
        return float(load.max()) if load.size else 0.0

    def wall_load_impulse(self):
        """Return the per-environment time-integrated native wall load."""
        impulse = self.solver.wall_load_impulse()
        if impulse.size == 1:
            return float(impulse[0])
        return impulse

    def wall_pressure_grid(self) -> np.ndarray:
        """Return native wall-load divided by native wall-cell area.

        This is a simulator-unit pressure proxy. It is not pascals until the wall
        material, geometry, and solver scales have been calibrated against physical
        measurements.
        """
        load = self.wall_load_grid()
        wall = getattr(
            self.solver, "_tree_wall" if self.tree is not None else "_wall", None
        )
        if wall is None or load.size == 0:
            return np.zeros_like(load)
        area = np.asarray(wall.cell_area, dtype=float)
        if area.shape != load.shape:
            raise RuntimeError("wall load and cell-area grids have incompatible shapes")
        return load / np.maximum(area, np.finfo(float).tiny)

    def wall_pressure_max(self) -> float:
        """Return the peak native wall-pressure proxy over the complete public step."""
        pressure = self.solver.wall_pressure_peak()
        return float(pressure.max()) if pressure.size else 0.0


    def catheter_node_radii(self) -> np.ndarray:
        proj = self.tree.project if self.tree is not None else self.contact_frame.project
        return np.array([proj(p).r for p in self.catheter_positions()])

    def wall_max_deflection(self) -> float:
        return self.solver.wall_max_deflection()      # tree-aware (per-edge HGO wall, L0d.1d)

    # --- aneurysm flow-diversion outputs (None if no aneurysm) ----------------
    # inflow/turnover are CUMULATIVE over the current window (since reset/sac_mark);
    # diversion is the CURRENT (static) neck coverage. Call sac_mark() at deployment
    # to isolate the post-deployment inflow/turnover from the pre-deployment phase.
    def sac_inflow_peak(self):
        """Peak neck inflow jet over the current window (a flow diverter lowers it)."""
        if not self.aneurysm_sacs:
            return 0.0
        vals = np.array([sac.inflow_peak() for sac in self.aneurysm_sacs], dtype=float)
        return float(vals[0]) if self.n_envs == 1 else vals

    def sac_turnover_time(self):
        """Sac washout time over the current window (a diverter lengthens it -> stasis)."""
        if not self.aneurysm_sacs:
            return float("inf")
        vals = np.array([sac.turnover_time() for sac in self.aneurysm_sacs], dtype=float)
        return float(vals[0]) if self.n_envs == 1 else vals

    def sac_diversion(self):
        """Current effective neck coverage of the deployed flow diverter (0 if none/missed)."""
        if not self.aneurysm_sacs:
            return 0.0
        vals = np.array([sac.last_diversion for sac in self.aneurysm_sacs], dtype=float)
        return float(vals[0]) if self.n_envs == 1 else vals

    def sac_mark(self) -> None:
        """Open a fresh aneurysm measurement window (call at flow-diverter deployment),
        keeping the sac-pressure equilibrium — so post-deployment stasis is isolated."""
        for sac in self.aneurysm_sacs:
            sac.mark_window()
