import threading

import numpy as np

from pocket_voice.model import Conversation


class FakeModel:
    config = {"llm": {"system_prompt": "be brief", "history_turns": 8}}

    def __init__(self, deltas, cancel_after=None):
        self.deltas = deltas
        self.cancel_after = cancel_after  # set the cancel event after this many sentences reach TTS
        self.spoken = []
        self.cancel = None

    def generate(self, messages, cancel=None):
        self.cancel = cancel
        yield from self.deltas

    def synthesize(self, text):
        self.spoken.append(text)
        if self.cancel_after is not None and len(self.spoken) >= self.cancel_after:
            self.cancel.set()
        return np.zeros(240, dtype=np.float32)


def _conversation(model):
    conv = Conversation.__new__(Conversation)  # skip the VAD, which needs model weights
    conv.model = model
    conv._history = []
    conv._last_reply = []
    return conv


DELTAS = ["First one. ", "Second one. ", "Third one."]


def test_full_reply_lands_in_history():
    conv = _conversation(FakeModel(DELTAS))
    kinds = [e.kind for e in conv.respond("hi")]
    assert kinds.count("audio") == 3 and kinds[-1] == "turn_done"
    assert conv._history[-1] == {"role": "assistant", "content": "First one. Second one. Third one."}


def test_cancel_stops_before_next_sentence():
    model = FakeModel(DELTAS, cancel_after=1)
    conv = _conversation(model)
    events = list(conv.respond("hi", threading.Event()))
    assert model.spoken == ["First one."]
    assert [e.kind for e in events] == ["assistant_text", "turn_done"]  # audio of a cut reply is dropped
    assert events[-1].timings["interrupted"] == 1
    assert conv._history[-1]["role"] == "assistant"


def test_truncate_keeps_only_what_was_heard():
    conv = _conversation(FakeModel(DELTAS))
    list(conv.respond("hi"))
    conv.truncate_last_reply(1)
    assert conv._history[-1] == {"role": "assistant", "content": "First one. ..."}


def test_truncate_to_nothing_drops_the_reply():
    conv = _conversation(FakeModel(DELTAS))
    list(conv.respond("hi"))
    conv.truncate_last_reply(0)
    assert conv._history == [{"role": "user", "content": "hi"}]


def test_truncate_is_a_no_op_when_last_turn_is_the_caller():
    conv = _conversation(FakeModel(DELTAS))
    conv._history = [{"role": "user", "content": "hi"}]
    conv.truncate_last_reply(2)
    assert conv._history == [{"role": "user", "content": "hi"}]
