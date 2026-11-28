"""pocket-voice: VAD + STT + LLM + TTS packaged as one loadable voice model."""

from pocket_voice.model import Conversation, Event, VoiceModel

__all__ = ["Conversation", "Event", "VoiceModel"]
