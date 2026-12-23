"""Topic-local reaction hints. No additional model call or persisted state."""

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from unicodedata import normalize
import json

from .config import MomentSectionConfig
from .models import NormalizedMessage

_LOCALES = ("zh-CN", "en-US", "ja-JP")
_INTEREST = {"high", "low", "neutral"}
_EMOTIONS = {
    "curiosity", "appreciation", "surprise", "joy", "regret", "concern",
    "confusion", "disagreement", "shyness", "disinterest", "none",
}


def _fold(text: str) -> str:
    return normalize("NFKC", text).casefold().strip()


def parse_cues(config: MomentSectionConfig) -> List[Tuple[str, str]]:
    """Literal matches only. Prefer the longest cue in each dimension."""
    if config.locale not in _LOCALES:
        raise ValueError("moment.locale: zh-CN / en-US / ja-JP")
    if len(config.cues) > 64:
        raise ValueError("moment.cues: maximum 64 entries")
    rules = []
    seen = set()
    for index, item in enumerate(config.cues):
        label, _, topic = _fold(item).partition(":")
        label, topic = label.strip(), topic.strip()
        key = (label in _INTEREST, topic)
        if label not in _INTEREST | _EMOTIONS or not 1 <= len(topic) <= 64 or key in seen:
            raise ValueError(f"moment.cues[{index}]: invalid label, topic or duplicate")
        seen.add(key)
        rules.append((label, topic))
    return sorted(rules, key=lambda rule: -len(rule[1]))


class MomentGuide:
    """Construct in the backend worker. Both hooks reuse the accepted-message cache."""

    def __init__(self, config: MomentSectionConfig) -> None:
        self.rules = parse_cues(config)
        self.window = config.carry_seconds
        self.planner = config.planner
        catalogs = json.loads(Path(__file__).with_name("moment.json").read_text(encoding="utf-8"))
        self.copy = catalogs[config.locale]

    def _match(self, text: str) -> Dict[str, str]:
        folded = _fold(text)
        result = {}
        for label, topic in self.rules:
            if topic in folded:
                result.setdefault("interest" if label in _INTEREST else "emotions", label)
        return result

    def render(
        self, accepted: Iterable[NormalizedMessage], session: str, target: str,
        now: int, *, planning: bool,
    ) -> str:
        if not session or (planning and not self.planner):
            return ""
        # Prefer newer timestamps, then the last accepted item within the same second.
        recent = sorted(
            (m for m in accepted if m.session_id == session and 0 <= now - m.timestamp <= 120),
            key=lambda m: m.timestamp,
        )[::-1]
        if not recent:
            return ""
        current = recent[0]
        if target:
            current = next((m for m in recent if m.message_id == target), None)
            if current is None:
                return ""
        if not (current.text.strip() or current.is_picture or current.is_emoji):
            return ""

        hints = self._match(current.text)
        lines = [self.copy["assess"]]
        # One hop only. Never carry a cue between participants, even in the same group.
        if not hints and self.window and current.reply_to:
            previous = self._previous(recent, current)
            if previous and previous.message_id == current.reply_to and now - previous.timestamp <= self.window:
                lines.append(self.copy["carry"])
                hints = self._match(previous.text)

        direct = not current.is_group or current.is_at or current.is_mentioned
        if current.raw_fields.get("mentions_other_user") and not direct:
            return ""
        if planning:
            if not direct:
                interest = hints.get("interest")
                if not interest and hints.get("emotions") == "disinterest":
                    interest = "low"
                if interest:
                    lines.append(self.copy["interest"][interest])
            lines.append(self.copy["planner"])
        else:
            emotion = hints.get("emotions")
            if emotion and not (emotion == "disinterest" and direct):
                lines.append(self.copy["emotions"][emotion])
            lines.append(self.copy["reply"])
        return "\n".join(lines)

    def _previous(
        self, recent: List[NormalizedMessage], current: NormalizedMessage,
    ) -> Optional[NormalizedMessage]:
        for message in recent[recent.index(current) + 1:]:
            if current.timestamp - message.timestamp > self.window:
                break
            if message.identity_key() == current.identity_key():
                return message
        return None
