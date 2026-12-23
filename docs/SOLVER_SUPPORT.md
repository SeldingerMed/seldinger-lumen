# Newton solver support matrix

This matrix is the contract for `lumen.newton.sim.NewtonGuidewireSim`: what works in a single simulation environment, what is vectorized across `n_envs > 1`, and which combinations intentionally fail fast. It tracks the explicit `NotImplementedError` paths in `lumen/newton/sim.py` so users do not discover solver limits only at runtime.

Legend: ✅ supported, ⚠️ supported with stated limits, 🚧 intentionally blocked / follow-up filed. A 🚧 row with no follow-up is an intentional model boundary rather than an untracked implementation gap. Follow-up links point at the implementation issues that own each remaining batched feature gap.

| Solver path | Single env (`n_envs=1`) | Batched envs (`n_envs>1`) | Runtime guard | Follow-up |
|---|---:|---:|---|---|
| Guidewire + tube wall contact | ✅ | ✅ | none | — |
| Deformable HGO wall | ✅ | ✅ | none | — |
| Anisotropic friction | ✅ | ✅ | none | — |
| 1-D `FlowField` coupling | ✅ | ✅ | none | — |
| Lumped `NewtonFlow` analytic fallback | ✅ | 🚧 | `batched flow requires the 1-D FlowField` | — |
| Finite clot deformation/damage | ✅ | ✅ with `FlowField`/device coupling | none for batched clot alone | — |
| Coaxial guidewire + catheter assembly | ✅ | ✅ | none | — |
| Axial friction in a coupled catheter | ✅ | ✅ per assembly | `bore_friction` must be finite, non-negative and fit in float32 | The raw solver defaults to 0. Paired navigation uses 0.1 (model parameter). |
| `TreeNavEnv` with a [catheter](WIRE_DATA.md#catheter-presets) (`straight`, `chaperon-5f`, `sl-10` or custom) | ✅ | 🚧 | `NotImplementedError: batched TreeNavEnv navigation is not supported` | Independent hand paths, per-rod wall readings and [mean wire drag in newtons](WIRE_DATA.md#force-to-advance-the-wire) are single-case only. |
| Stent-retriever capture/slip/fragmentation | ✅ | ✅ with `FlowField`/clot coupling | `batched stent-retriever retrieval requires the 1-D FlowField coupling path` for non-`FlowField` batched sims | — |
| Vascular-tree contact | ✅ | ✅ | none | — |
| Tree + sim-level `lumen_field` | 🚧 | 🚧 | `tree contact takes R0 from each edge's lumen field` | [#55](https://github.com/SeldingerMed/seldinger-lumen/issues/55) |
| Tree + `FlowField` coupling | ✅ | ✅ | `tree flow requires the 1-D FlowField edge-graph path` for non-`FlowField` flow objects | — |
| Tree + clot coupling | 🚧 | 🚧 | `edge-aware tree clot coupling is not wired yet` | [#55](https://github.com/SeldingerMed/seldinger-lumen/issues/55) |
| Aneurysm + flow diverter | ✅ with `FlowField` | ✅ with `FlowField` | none | — |
| Aneurysm without `FlowField` | 🚧 | 🚧 | `an aneurysm needs the 1-D FlowField` | — |

## Follow-up implementation tracker

| Gap | Implementation issue | Required closure evidence |
|---|---|---|

| Tree clot coupling | [#55](https://github.com/SeldingerMed/seldinger-lumen/issues/55) | Per-edge clot spans and graph-indexed clot grids. Batched tree contact is covered by a two-env tree contact test on a procedural tree, and `FlowField` drag is covered on procedural trees; clot remains guarded until it has edge-aware graph fields instead of a single route centerline. |

## Closed batched gaps

### Coaxial batching (#53)

The coupled solver and the paired navigation check use the same [curved bore](plans/catheter-and-wire.md#curved-bore) for the shaft and both openings. The solver applies soft contact in each assembly. Only paired navigation checks the full span after each substep. It projects small contact errors on both rods, checks the stored positions again and stops on an unresolved fit. A raw solver step does not certify containment.

Batched coaxial guidewire + catheter assemblies now allocate one guidewire rod, one catheter rod, one guidewire base, and one catheter base per env. Bodies are created as contiguous per-env assemblies so tube/tree wall contact can map body ids to the correct env wall block, while the coaxial coupling kernel restricts each guidewire to its own env's catheter centerline. Closure evidence: a two-env coaxial construction/step test drives independent guidewire and catheter base arrays and preserves the existing single-env coaxial coverage.

### Stent-retriever batching (#54)

Batched stent-retriever capture/slip/fragmentation is supported when the sim uses the 1-D `FlowField` clot/device coupling path. The remaining guard requires `FlowField` for batched retrieval because the analytic lumped flow path is still single-env.

### Tree FlowField coupling (#55)

Tree contact uses per-edge lumen fields and route-centered actuation, and is now safe in batched simulations by allocating independent env×edge wall deformation/load blocks over the shared procedural tree graph. Tree `FlowField` coupling is edge-aware: it feeds env×edge radius blocks to the flow solve and samples drag by each guidewire node's projected edge and edge-local arc length. Tree clot grids remain intentionally blocked because clot spans are still parameterized by one linear centerline; tree clots must first become edge-aware rather than reusing the straight/route centerline arrays.

## Batched aneurysm flow-diverter support

Aneurysm flow diversion is batched when the sim uses the 1-D `FlowField`: each env owns an independent `AneurysmSac`, can use distinct aneurysm/diverter parameters, and reads the corresponding env block from the batched pressure field. The remaining physics limit is the same as the single-env path: sac→parent back-reaction is not fed into the 1-D parent-flow solve, so the model captures diverter-induced sac stasis but not a neck draw that perturbs parent-vessel through-flow. Aneurysm simulations without `FlowField` remain guarded because the sac requires live neck pressure `P(s_neck)`.

## Development rule

When adding a new solver combination, update this file in the same PR as the implementation and add a regression test that covers both the newly supported path and any combinations that remain intentionally blocked. Do not remove a `NotImplementedError` unless the corresponding row moves from 🚧 to ✅/⚠️.
