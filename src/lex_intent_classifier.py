"""
AWS Lex intent classifier simulation.
Models the NLU intent recognition that Amazon Connect uses via AWS Lex integration
to route speech-based IVR calls to the correct queue or flow.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class IntentMatch:
    intent_name: str
    confidence: float       # 0.0 – 1.0
    slots: Dict[str, str] = field(default_factory=dict)
    is_fallback: bool = False

    @property
    def is_confident(self) -> bool:
        return self.confidence >= 0.7

    @property
    def requires_confirmation(self) -> bool:
        return 0.5 <= self.confidence < 0.7


@dataclass
class LexResponse:
    session_id: str
    input_transcript: str
    best_match: Optional[IntentMatch]
    all_matches: List[IntentMatch] = field(default_factory=list)
    dialog_state: str = "Fulfilled"  # ReadyForFulfillment, Failed, ElicitSlot

    @property
    def routable(self) -> bool:
        return (
            self.best_match is not None
            and self.best_match.is_confident
            and not self.best_match.is_fallback
        )


# Intent keyword vocabulary — maps phrases to intents
_INTENT_VOCABULARY: Dict[str, List[str]] = {
    "BillingEnquiry": [
        "bill", "billing", "invoice", "payment", "charge", "overcharge",
        "direct debit", "statement", "refund",
    ],
    "TechnicalIssue": [
        "not working", "broken", "error", "issue", "problem", "fault",
        "outage", "slow", "crash", "connection",
    ],
    "AccountUpdate": [
        "update", "change", "address", "email", "password", "details",
        "personal", "profile", "account",
    ],
    "CancelService": [
        "cancel", "cancellation", "terminate", "end", "close account",
        "leaving", "switch", "leave",
    ],
    "GeneralEnquiry": [
        "help", "question", "information", "find out", "what", "how",
        "general",
    ],
}

FALLBACK_INTENT = "FallbackIntent"
CONFIDENCE_HIGH = 0.9
CONFIDENCE_MEDIUM = 0.65
CONFIDENCE_LOW = 0.3


class LexIntentClassifier:
    """
    Simulates AWS Lex intent classification for Amazon Connect IVR.
    Uses keyword matching to assign intents and confidence scores.
    In production, this logic lives inside a trained AWS Lex bot.
    """

    def classify(self, utterance: str, session_id: str = "sess-001") -> LexResponse:
        """Classify a caller utterance and return a LexResponse."""
        if not utterance or not utterance.strip():
            return LexResponse(
                session_id=session_id,
                input_transcript=utterance,
                best_match=IntentMatch(
                    intent_name=FALLBACK_INTENT,
                    confidence=1.0,
                    is_fallback=True,
                ),
                dialog_state="Failed",
            )

        matches = self._score_all_intents(utterance.lower())
        if not matches:
            best = IntentMatch(intent_name=FALLBACK_INTENT, confidence=1.0, is_fallback=True)
            return LexResponse(
                session_id=session_id,
                input_transcript=utterance,
                best_match=best,
                all_matches=[best],
                dialog_state="Failed",
            )

        # Sort by confidence descending
        matches.sort(key=lambda m: m.confidence, reverse=True)
        top = matches[0]

        dialog_state = "Fulfilled" if top.is_confident else "ElicitSlot"
        return LexResponse(
            session_id=session_id,
            input_transcript=utterance,
            best_match=top,
            all_matches=matches,
            dialog_state=dialog_state,
        )

    def _score_all_intents(self, text: str) -> List[IntentMatch]:
        matches: List[IntentMatch] = []
        for intent, keywords in _INTENT_VOCABULARY.items():
            hits = [kw for kw in keywords if kw in text]
            if hits:
                # Confidence based on keyword density
                confidence = min(1.0, len(hits) * 0.25 + 0.5)
                matches.append(IntentMatch(
                    intent_name=intent,
                    confidence=round(confidence, 2),
                    slots={"matched_keywords": ",".join(hits)},
                ))
        return matches

    def get_supported_intents(self) -> List[str]:
        return list(_INTENT_VOCABULARY.keys()) + [FALLBACK_INTENT]

    def is_cancellation_intent(self, response: LexResponse) -> bool:
        return (
            response.best_match is not None
            and response.best_match.intent_name == "CancelService"
            and response.best_match.is_confident
        )
