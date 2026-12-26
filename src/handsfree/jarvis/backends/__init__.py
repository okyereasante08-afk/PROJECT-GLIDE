"""Model backends for Jarvis. All share one interface (base.Backend), so the model is
chosen by one setting: config.JARVIS_BACKEND."""
from ... import config


def make_backend(name=None):
    name = name or config.JARVIS_BACKEND
    if name == "fake":
        from .fake import ScriptedBackend
        return ScriptedBackend()
    if name == "gemini":
        from .gemini import GeminiBackend
        return GeminiBackend()
    if name == "ollama":
        from .ollama import OllamaBackend
        return OllamaBackend()
    raise ValueError(f"Jarvis backend {name!r} is not available yet")
