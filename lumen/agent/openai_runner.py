"""Run a model zero-shot on the agent suite through any OpenAI-compatible chat API.

The model gets the briefing, the tools (``lumen.agent.session.TOOLS``) and a fluoroscopy frame,
and drives the wire by calling tools; nothing is fine-tuned or shown in advance. After every call
it receives the readout as the tool result and the new frame as an image. Only the latest
``keep_images`` frames stay in the conversation, so the context does not grow without bound.

Spending is capped. OpenRouter reports each call's cost, and so does any endpoint given a price
per million tokens; a call whose cost cannot be known stops the attempt, because a cap that
cannot be checked is not a cap. The run stops before the call that would start past the cap.
The API key is read from an environment variable and never written anywhere.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from lumen.agent.session import BRIEFING, TOOLS, AgentTask, Session

OPENROUTER = "https://openrouter.ai/api/v1"
INSTRUCTIONS = BRIEFING + (
    " Act only through the tools. Each reply should call a tool; think briefly first if you "
    "need to. There is no one to ask.")


@dataclass
class Prices:
    """US dollars per million tokens, for endpoints that do not report cost."""
    prompt: float
    completion: float

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.prompt + completion_tokens * self.completion) / 1e6


def http_transport(base_url: str, api_key: str, timeout: float = 180.0, retries: int = 3):
    """POST JSON to ``base_url/chat/completions``, retrying rate limits and server errors."""
    url = base_url.rstrip("/") + "/chat/completions"
    host = urllib.parse.urlparse(url).netloc

    def post(payload: dict) -> dict:
        body = json.dumps(payload).encode()
        last = ""
        for attempt in range(retries + 1):
            req = urllib.request.Request(url, data=body, method="POST", headers={
                "Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
                "X-Title": "Lumen agent benchmark"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode())
            except urllib.error.HTTPError as exc:
                last = f"HTTP {exc.code} from {host}"
                if exc.code not in (408, 409, 429) and exc.code < 500:
                    break
            except (urllib.error.URLError, TimeoutError, ValueError) as exc:
                last = f"{type(exc).__name__} from {host}"
            if attempt < retries:
                time.sleep(2.0 * 2 ** attempt)
        raise RuntimeError(last)

    return post


def _image_part(png: bytes) -> dict:
    return {"type": "image_url",
            "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}


def _prune_images(messages: list, keep: int):
    seen = 0
    for m in reversed(messages):
        if m.get("role") != "user" or not isinstance(m.get("content"), list):
            continue
        parts = []
        for part in m["content"]:
            if part.get("type") == "image_url":
                seen += 1
                if seen > keep:
                    part = {"type": "text", "text": "[earlier frame removed]"}
            parts.append(part)
        m["content"] = parts


def run_model(task: AgentTask, model: str, post, *, budget_usd: float,
              prices: Prices | None = None, keep_images: int = 2, max_tokens: int = 2048,
              temperature: float = 0.0, env=None, seed: int = 0) -> dict:
    """One attempt by ``model`` at ``task``; ``post(payload) -> response`` is the transport."""
    session = Session(task, agent=model, env=env, seed=seed)
    first = session.start()
    messages = [{"role": "system", "content": INSTRUCTIONS},
                {"role": "user", "content": [{"type": "text", "text": first["text"]},
                                             _image_part(first["image_png"])]}]
    tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                               "parameters": t["parameters"]}} for t in TOOLS]
    usage = {"model": model, "budget_usd": budget_usd, "cost_usd": 0.0, "prompt_tokens": 0,
             "completion_tokens": 0, "model_turns": 0}
    idle = 0
    while not session.done:
        if usage["cost_usd"] >= budget_usd:
            session.close("spending cap reached")
            break
        if usage["model_turns"] >= task.max_calls + 10:
            session.close("too many replies without progress")
            break
        try:
            resp = post({"model": model, "messages": messages, "tools": tools,
                         "tool_choice": "auto", "max_tokens": max_tokens,
                         "temperature": temperature, "usage": {"include": True}})
        except RuntimeError as exc:
            usage["error"] = str(exc)
            session.close("API error")
            break
        usage["model_turns"] += 1
        u = resp.get("usage") or {}
        pt, ct = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
        usage["prompt_tokens"] += pt
        usage["completion_tokens"] += ct
        cost = u.get("cost")
        if cost is None and prices is not None:
            cost = prices.cost(pt, ct)
        if cost is None:
            usage["error"] = "the endpoint reported no cost and no prices were given"
            session.close("cost unknown")
            break
        usage["cost_usd"] += float(cost)
        choices = resp.get("choices") or []
        if not choices:
            usage["error"] = "the endpoint returned no choices"
            session.close("API error")
            break
        msg = choices[0].get("message") or {}
        calls = msg.get("tool_calls") or []
        messages.append({"role": "assistant", "content": msg.get("content") or "",
                         **({"tool_calls": calls} if calls else {})})
        if not calls:
            idle += 1
            if idle >= 3:
                session.close("stopped calling tools")
                break
            messages.append({"role": "user", "content": "Reply with a tool call: move, "
                                                        "set_view or finish."})
            continue
        idle = 0
        image = None
        for call in calls:
            fn = call.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
                if not isinstance(args, dict):
                    raise ValueError
            except ValueError:
                args = {"_unparsed": str(fn.get("arguments"))[:200]}
            result = session.call(fn.get("name", ""), args)
            messages.append({"role": "tool", "tool_call_id": call.get("id", ""),
                             "content": result["text"]})
            image = result["image_png"] or image
            if session.done:
                break
        if not session.done and image is not None:
            messages.append({"role": "user", "content": [
                {"type": "text", "text": "Fluoroscopy after your last call."}, _image_part(image)]})
            _prune_images(messages, keep_images)
    usage["cost_usd"] = round(usage["cost_usd"], 6)
    episode = session.episode
    episode.usage = usage
    return episode.to_dict()


def run_suite(tasks, model: str, post, *, budget_usd: float, out_dir=None, **kw) -> list[dict]:
    """Run ``model`` on each task in turn under one total spending cap; save each episode."""
    episodes, spent = [], 0.0
    for t in tasks:
        left = budget_usd - spent
        if left <= 0:
            break
        ep = run_model(t, model, post, budget_usd=left, **kw)
        spent += ep["usage"]["cost_usd"]
        episodes.append(ep)
        if out_dir is not None:
            os.makedirs(out_dir, exist_ok=True)
            name = f"{model.replace('/', '__')}--{t.name}.json"
            with open(os.path.join(out_dir, name), "w") as fh:
                json.dump(ep, fh)
    return episodes
