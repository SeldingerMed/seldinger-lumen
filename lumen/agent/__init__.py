"""Lumen for agents: drive the wire through tools, watch it on fluoroscopy, get a judged result.

``lumen.agent.session`` is the seat any agent takes (a frontier model, a script, a person),
``lumen.agent.suite`` the fixed task suite and scoring, ``lumen.agent.mcp`` a Model Context
Protocol server so tool-using agents can plug in, and ``lumen.agent.openai_runner`` runs a model
behind any OpenAI-compatible chat API zero-shot on the suite under a spending cap.
"""

from lumen.agent.session import AGENT_PROTOCOL, TOOLS, AgentTask, Episode, Session, verify_episode
from lumen.agent.stress_bench import FluoroTipAgent, run_visual_stress_suite

__all__ = [
    "AGENT_PROTOCOL",
    "TOOLS",
    "AgentTask",
    "Episode",
    "FluoroTipAgent",
    "Session",
    "run_visual_stress_suite",
    "verify_episode",
]
