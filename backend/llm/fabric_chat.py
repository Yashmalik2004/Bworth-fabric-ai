"""Feature 3: chat about the active fabric, with the photo and analysis carried in the conversation.

History is a list of plain ``{"role", "content"}`` dicts so it can live in ``st.session_state`` (one history per
fabric record). Each request re-sends the photo + context as the first user turn, followed by the history; the
provider caches that prefix, so the image is not uploaded again by the user and costs little to resend.
"""

from __future__ import annotations

from typing import Sequence

from backend.llm.client import ChatTurn, LLMProvider
from backend.llm.context import FabricRecord
from backend.llm.images import TextPart
from backend.llm.prompts import CHAT_SYSTEM

MAX_HISTORY_TURNS = 40            # older turns are dropped from what is sent (still shown in the UI)


def build_turns(active: FabricRecord, history: Sequence[dict], question: str,
                others: Sequence[FabricRecord] = ()) -> list[ChatTurn]:
    intro = ("Active fabric analysis:\n" + active.context_json())
    if others:
        intro += "\n\nOther fabrics analysed in this session (no photos):\n" + "\n\n".join(
            o.context_json(include_report=True) for o in others)
    first = ChatTurn("user", [active.image, TextPart(intro)])
    ack = ChatTurn("assistant", [TextPart("Understood. I have the photo and the analysis. What would you like to know?")])
    turns = [first, ack]
    for m in list(history)[-MAX_HISTORY_TURNS:]:
        turns.append(ChatTurn(m["role"], [TextPart(m["content"])]))
    turns.append(ChatTurn("user", [TextPart(question)]))
    return turns


def ask(provider: LLMProvider, active: FabricRecord, history: list[dict], question: str,
        others: Sequence[FabricRecord] = ()) -> str:
    """Answer ``question`` and append both messages to ``history`` (only on success)."""
    question = question.strip()
    if not question:
        raise ValueError("Empty question.")
    answer = provider.chat(system=CHAT_SYSTEM, turns=build_turns(active, history, question, others))
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})
    return answer
