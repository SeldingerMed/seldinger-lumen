# Agents

Lumen can be driven by an agent the way an interventionalist drives a wire: by tools, watching fluoroscopy. Any agent can plug in. A frontier model behind a chat API, a script, a reinforcement-learning policy, or a person at an MCP client all get the same seat. The simulator, not the agent, decides whether the wire reached the target.

## What the agent sees and does

Each observation is a fluoroscopy frame plus a short readout. The frame shows the wire as a thin black line on a contrast road-map of the patient's arteries, with a white ring around the target. It is rendered from the case's own vessel lumen with the C-arm convention Lumen's viewer uses: LAO positive, cranial positive, patient right on the left of an AP image. The readout gives procedure time used, how far the wire has been fed in and turned at the hub, and how hard it presses on the vessel wall, which is what an operator feels in the hand. The agent never sees the route, the distance left or the simulator's state.

| Tool | What it does |
|---|---|
| `move(advance_mm, rotate_deg)` | Push or pull the wire (up to 20 mm a call) and turn it at the hub (up to 180°), together. Spread over simulator steps of at most 2 mm each. |
| `set_view(lao_deg, cra_deg, field_mm)` | Swing the C-arm or zoom. Costs no procedure time. |
| `finish(reached)` | End the attempt with the agent's own verdict. |

An attempt ends when the tip reaches the target, when the agent calls `finish`, or when procedure time (400 steps) or tool calls (60) run out. A `finish(reached=true)` with the tip elsewhere is recorded as a false claim.

## Plugging in

**Python.** `lumen.agent.Session(task)` gives `start()` and `call(name, args)`, which return the readout text and the frame as PNG bytes, and `close()`, which ends the attempt and returns the `Episode` (actions, calls, judged outcome, digest).

**MCP.** `lumen agent mcp --out runs` serves the tools over stdio to any Model Context Protocol client, plus `list_tasks` and `start_task`:

```json
{"mcpServers": {"lumen": {"command": "lumen", "args": ["agent", "mcp", "--out", "runs"]}}}
```

**A model behind a chat API.** `lumen agent run` drives any OpenAI-compatible endpoint. OpenRouter is the default, so one key reaches most frontier models:

```bash
export OPENROUTER_API_KEY=...
lumen agent run --model anthropic/claude-opus-5.5 --budget-usd 10 --out runs/opus
lumen agent board runs/opus
```

The run is zero-shot: the model gets the briefing, the tools and the frames, and nothing else. `--budget-usd` is a hard cap for the whole run, checked before every call against the cost the endpoint reports. Endpoints that do not report cost need `--price PROMPT COMPLETION` (USD per million tokens). Only the latest two frames stay in the conversation (`--keep-images`).

**Training.** For reinforcement learning, the same anatomy is available as Gymnasium environments (`lumen.envs.registration`) with Stable-Baselines3 and CleanRL adapters (`lumen.rl`).

## The suite

`lumen agent tasks` lists twelve tasks on the real anatomy that ships with Lumen, in four tiers:

| Tier | Tasks | What it means |
|---|---|---|
| easy | right ICA (TOF MRA), right MCA (CTA aneurysm case), left common carotid | reached by a scripted operator in under 70 steps |
| medium | abdomen right iliac, right PComm (TOF MRA), aorta left iliac | reached by the script in 70 to 150 steps |
| hard | left ICA and left carotid siphon (head-neck CTA), brachiocephalic trunk | reached by the script in more than 150 steps |
| open | left common carotid from the aortic arch, right MCA (TOF MRA), right ACA (head-neck CTA) | not reached by the script in the 400-step procedure time |

Every task's vessel is at least as wide as the wire all the way to the target (`TreeNavEnv.narrowest_lumen`), so every task can be reached without going through the wall. Scans can lose a small artery's signal and draw it narrower than any wire; routes like that are left out.

The scripted reference (`lumen agent run --model scripted`) reads the route from the simulator, which no agent sees, so it is a reference line rather than a competitor.

## Scores and verification

`lumen agent board FOLDER` ranks agents by safe reach (target reached with the wall overlap within 0.3 mm), then mean progress (the share of the way from the start to the target the tip covered), then cost. It also reports safe reach by tier and false claims of success. Pass `--by-stress` to break rows down by `(agent, stress preset)`. Each episode file stores every simulator action and tool call, the judged outcome, any active visual-stress configuration, the token and cost record, and a SHA-256 digest of all of them. `lumen agent verify FILE` replays the actions without the agent and recomputes every judged field: reached, safe, steps, overlap, peak wall force, progress, how the attempt ended and the agent's claim. Cost comes from the provider's bill, so replay cannot check it; the board reports it as recorded.

## Visual-stress evaluation

Pass `--stress PRESET` (`clean`, `mild`, `moderate`, `severe`, `motion_halo`, `bolus_washout`, `low_dose`, `device_clutter`) to `lumen agent run` or `lumen agent mcp` to evaluate closed-loop navigation under physical DSA degradation (see [DSA_STRESS.md](DSA_STRESS.md)). `lumen agent stress-eval` sweeps the zero-cost pure-fluoroscopy baseline (`FluoroTipAgent`, also selectable with `--model fluoro-tip`) across presets and reports safe reach, progress, wall force, and false-claim rates by stress severity:

```bash
lumen agent stress-eval --tasks tof-right-ica --presets clean mild moderate severe --out runs/stress
lumen agent board runs/stress --by-stress
```
