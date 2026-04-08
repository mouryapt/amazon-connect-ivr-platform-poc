"""
Amazon Connect IVR contact flow engine.
Models the core routing logic that lives inside Amazon Connect contact flows,
expressed as testable Python — replicates the decision tree that Lambda functions
execute during IVR call routing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class ContactFlowResult(Enum):
    ROUTE_TO_QUEUE = "route_to_queue"
    ROUTE_TO_AGENT = "route_to_agent"
    PLAY_MESSAGE = "play_message"
    TRANSFER_TO_FLOW = "transfer_to_flow"
    DISCONNECT = "disconnect"
    LEX_BOT = "lex_bot"


class CustomerSegment(Enum):
    PREMIUM = "premium"
    STANDARD = "standard"
    NEW = "new"
    UNKNOWN = "unknown"


@dataclass
class CallerContext:
    """Represents the context available during an IVR call in Amazon Connect."""
    phone_number: str
    dtmf_input: str = ""           # touchtone key press (0-9, *, #)
    speech_intent: str = ""        # AWS Lex recognised intent
    customer_id: Optional[str] = None
    customer_segment: CustomerSegment = CustomerSegment.UNKNOWN
    queue_depth: int = 0
    is_business_hours: bool = True
    previous_contacts: int = 0
    language_code: str = "en-GB"

    @property
    def is_repeat_caller(self) -> bool:
        return self.previous_contacts > 0

    @property
    def is_premium(self) -> bool:
        return self.customer_segment == CustomerSegment.PREMIUM


@dataclass
class RoutingDecision:
    result: ContactFlowResult
    target: str             # queue name, agent ARN, flow name, or message key
    priority: int = 5       # 1 = highest, 10 = lowest
    metadata: Dict[str, Any] = field(default_factory=dict)
    reason: str = ""


class ContactFlowRouter:
    """
    IVR routing engine modelling Amazon Connect contact flow decision logic.

    Routing priority:
    1. Out of hours → play message or voicemail
    2. Premium customer → priority queue
    3. High queue depth + repeat caller → callback offer
    4. DTMF input routing (touchtone menu)
    5. Lex intent routing (speech-driven)
    6. Default queue
    """

    OUT_OF_HOURS_QUEUE = "out-of-hours-voicemail"
    PREMIUM_QUEUE = "premium-support"
    STANDARD_QUEUE = "general-support"
    CALLBACK_FLOW = "callback-request-flow"
    WELCOME_FLOW = "welcome-message-flow"

    HIGH_QUEUE_THRESHOLD = 10

    # DTMF menu: key → (queue_name, label)
    DTMF_MENU: Dict[str, tuple] = {
        "1": ("billing-support", "Billing"),
        "2": ("technical-support", "Technical Support"),
        "3": ("account-management", "Account Management"),
        "0": ("general-support", "General Enquiries"),
        "*": ("callback-request-flow", "Request Callback"),
    }

    # Lex intent → queue mapping
    LEX_INTENT_MAP: Dict[str, str] = {
        "BillingEnquiry": "billing-support",
        "TechnicalIssue": "technical-support",
        "AccountUpdate": "account-management",
        "CancelService": "account-management",
        "GeneralEnquiry": "general-support",
    }

    def route(self, ctx: CallerContext) -> RoutingDecision:
        """Apply routing priority rules and return a RoutingDecision."""

        # Rule 1: Out of business hours
        if not ctx.is_business_hours:
            return RoutingDecision(
                result=ContactFlowResult.ROUTE_TO_QUEUE,
                target=self.OUT_OF_HOURS_QUEUE,
                priority=1,
                reason="Outside business hours",
            )

        # Rule 2: Premium customer → priority queue
        if ctx.is_premium:
            return RoutingDecision(
                result=ContactFlowResult.ROUTE_TO_QUEUE,
                target=self.PREMIUM_QUEUE,
                priority=1,
                reason="Premium customer — priority routing",
                metadata={"customer_id": ctx.customer_id},
            )

        # Rule 3: High queue depth + repeat caller → callback
        if ctx.queue_depth >= self.HIGH_QUEUE_THRESHOLD and ctx.is_repeat_caller:
            return RoutingDecision(
                result=ContactFlowResult.TRANSFER_TO_FLOW,
                target=self.CALLBACK_FLOW,
                priority=2,
                reason=f"Queue depth {ctx.queue_depth} — offering callback to repeat caller",
            )

        # Rule 4: DTMF touchtone input
        if ctx.dtmf_input and ctx.dtmf_input in self.DTMF_MENU:
            queue, label = self.DTMF_MENU[ctx.dtmf_input]
            return RoutingDecision(
                result=ContactFlowResult.ROUTE_TO_QUEUE,
                target=queue,
                priority=3,
                reason=f"DTMF {ctx.dtmf_input} → {label}",
            )

        # Rule 5: Lex intent routing (speech)
        if ctx.speech_intent and ctx.speech_intent in self.LEX_INTENT_MAP:
            queue = self.LEX_INTENT_MAP[ctx.speech_intent]
            return RoutingDecision(
                result=ContactFlowResult.ROUTE_TO_QUEUE,
                target=queue,
                priority=3,
                reason=f"Lex intent '{ctx.speech_intent}' → {queue}",
            )

        # Rule 6: Default — general support queue
        return RoutingDecision(
            result=ContactFlowResult.ROUTE_TO_QUEUE,
            target=self.STANDARD_QUEUE,
            priority=5,
            reason="Default routing — no specific intent or DTMF match",
        )

    def get_available_dtmf_options(self) -> List[Dict[str, str]]:
        return [{"key": k, "label": v[1], "queue": v[0]} for k, v in self.DTMF_MENU.items()]
