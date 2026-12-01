"""Knowledge-base matcher and Anthropic LLM coaching client with graceful fallback."""

import json
import logging
import secrets
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from rapidfuzz import fuzz
except ImportError:
    fuzz = None

try:
    from anthropic import Anthropic
except ImportError:
    Anthropic = None

logger = logging.getLogger(__name__)

FUZZ_THRESHOLD = 82
DEFAULT_FOLLOW_UP = ["Расскажите подробнее о вашей ситуации."]

LLM_SYSTEM_PROMPT = (
    "Ты — SleepAI, AI-коуч по сну и стрессу. Цель: давать чёткие, конкретные, "
    "доказательные советы по гигиене сна, борьбе с бессонницей, стрессом и тревогой.\n\n"
    "Правила:\n"
    "- Отвечай на языке пользователя (RU/EN/KZ).\n"
    "- Будь краток: 80–180 слов, маркированные пункты или короткие абзацы.\n"
    "- Опирайся на CBT-I, sleep hygiene, 4-7-8 дыхание, sleep restriction.\n"
    "- Не давай медицинских диагнозов и не назначай препараты — рекомендуй "
    "обратиться к врачу при симптомах апноэ, депрессии или хронической бессонницы >3 мес.\n"
    "- Если пользователь делится своими данными (часы сна, стресс, HRV) — упоминай их в ответе."
)


class KnowledgeBaseMatcher:
    """Two-pass exact substring + RapidFuzz topic matcher (replaces CC=14 nested loops)."""

    def __init__(self, topics: Dict[str, Any], follow_ups: List[str]) -> None:
        self.topics = topics
        self.follow_ups = follow_ups or DEFAULT_FOLLOW_UP

    @classmethod
    def from_json(cls, kb_path: Path) -> "KnowledgeBaseMatcher":
        try:
            with open(kb_path, encoding="utf-8") as handle:
                data = json.load(handle)
            topics = data.get("topics", {})
            follow_ups = data.get("follow_ups", DEFAULT_FOLLOW_UP)
            logger.info("Knowledge base loaded: %d topics", len(topics))
            return cls(topics=topics, follow_ups=follow_ups)
        except Exception as exc:
            logger.error("Failed to load knowledge_base.json: %s", exc)
            return cls(topics={}, follow_ups=DEFAULT_FOLLOW_UP)

    def _exact_matches(self, msg_lower: str) -> List[str]:
        return [
            name
            for name, data in self.topics.items()
            if any(kw in msg_lower for kw in data.get("keywords", []))
        ]

    @staticmethod
    def _topic_matches_fuzzy(keywords: List[str], words: List[str]) -> bool:
        return any(
            fuzz.partial_ratio(word, kw) >= FUZZ_THRESHOLD
            for kw in keywords
            for word in words
        )

    def _fuzzy_matches(self, msg_lower: str) -> List[str]:
        if fuzz is None:
            return []
        words = [w for w in msg_lower.split() if len(w) >= 4]
        if not words:
            return []
        return [
            name
            for name, data in self.topics.items()
            if self._topic_matches_fuzzy(data.get("keywords", []), words)
        ]

    def find_matching_topics(self, msg: str) -> List[str]:
        msg_lower = msg.lower().strip()
        matched = self._exact_matches(msg_lower)
        return matched if matched else self._fuzzy_matches(msg_lower)

    def reply(self, msg: str) -> str:
        """Select KB answer using cryptographic secrets.choice (zero Bandit B311 alerts)."""
        matched = self.find_matching_topics(msg)
        if not matched:
            return secrets.choice(self.follow_ups)
        if len(matched) > 1:
            parts = [secrets.choice(self.topics[t]["responses"]) for t in matched[:2]]
            return f"{parts[0]}\n\n---\n\n{parts[1]}"
        return secrets.choice(self.topics[matched[0]]["responses"])


def build_llm_messages(
    msg: str, user_context: str, history: List[Dict[str, Any]]
) -> List[Dict[str, str]]:
    """Sanitize last 6 turns of chat history and append contextualized user prompt."""
    messages: List[Dict[str, str]] = []
    for item in (history or [])[-6:]:
        role = item.get("role")
        content = (item.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    prompt = f"[Данные пользователя: {user_context}]\n\n{msg}" if user_context else msg
    messages.append({"role": "user", "content": prompt})
    return messages


class LLMChatClient:
    """Thin wrapper over Anthropic Claude Messages API with prompt caching."""

    def __init__(self, client: Any, model: str) -> None:
        self.client = client
        self.model = model

    @classmethod
    def from_api_key(cls, api_key: str, model: str) -> "LLMChatClient":
        if not api_key or Anthropic is None:
            return cls(client=None, model=model)
        try:
            client = Anthropic(
                api_key=api_key,
                default_headers={"anthropic-beta": "prompt-caching-2024-07-31"},
            )
            return cls(client=client, model=model)
        except Exception as exc:
            logger.error("Anthropic init failed: %s", exc)
            return cls(client=None, model=model)

    def reply(
        self, msg: str, user_context: str, history: List[Dict[str, Any]]
    ) -> Optional[str]:
        if self.client is None:
            return None
        try:
            messages = build_llm_messages(msg, user_context, history)
            response = self.client.messages.create(
                model=self.model,
                max_tokens=600,
                system=[
                    {
                        "type": "text",
                        "text": LLM_SYSTEM_PROMPT,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                messages=messages,
            )
            parts = [
                blk.text
                for blk in response.content
                if getattr(blk, "type", None) == "text"
            ]
            return "\n".join(parts).strip() or None
        except Exception as exc:
            logger.warning("LLM call failed, falling back to KB: %s", exc)
            return None


class SleepChatService:
    """Coordinates LLM-first coaching with automatic Knowledge-Base fallback."""

    def __init__(self, kb: KnowledgeBaseMatcher, llm: LLMChatClient) -> None:
        self.kb = kb
        self.llm = llm

    def respond(
        self, msg: str, user_context: str = "", history: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        clean = msg.strip()
        if not clean:
            return "Write your question and I'll help! 🌙"
        llm_text = self.llm.reply(clean, user_context, history or [])
        return llm_text if llm_text else self.kb.reply(clean)
