"""
Tests for ContactFlowRouter — IVR routing priority rules.
"""
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.contact_flow_engine import (
    CallerContext,
    ContactFlowResult,
    ContactFlowRouter,
    CustomerSegment,
    RoutingDecision,
)


def make_ctx(**overrides):
    defaults = dict(
        phone_number="+441234567890",
        dtmf_input="",
        speech_intent="",
        customer_id=None,
        customer_segment=CustomerSegment.STANDARD,
        queue_depth=0,
        is_business_hours=True,
        previous_contacts=0,
        language_code="en-GB",
    )
    defaults.update(overrides)
    return CallerContext(**defaults)


# ------------------------------------------------------------------ #
# TestOutOfHoursRouting                                                #
# ------------------------------------------------------------------ #

class TestOutOfHoursRouting:

    def setup_method(self):
        self.router = ContactFlowRouter()

    def test_out_of_hours_routes_to_voicemail(self):
        ctx = make_ctx(is_business_hours=False)
        decision = self.router.route(ctx)
        assert decision.target == ContactFlowRouter.OUT_OF_HOURS_QUEUE

    def test_out_of_hours_priority_is_1(self):
        ctx = make_ctx(is_business_hours=False)
        decision = self.router.route(ctx)
        assert decision.priority == 1

    def test_out_of_hours_overrides_premium(self):
        ctx = make_ctx(is_business_hours=False, customer_segment=CustomerSegment.PREMIUM)
        decision = self.router.route(ctx)
        assert decision.target == ContactFlowRouter.OUT_OF_HOURS_QUEUE


# ------------------------------------------------------------------ #
# TestPremiumRouting                                                   #
# ------------------------------------------------------------------ #

class TestPremiumRouting:

    def setup_method(self):
        self.router = ContactFlowRouter()

    def test_premium_customer_routes_to_premium_queue(self):
        ctx = make_ctx(customer_segment=CustomerSegment.PREMIUM, customer_id="CUST-001")
        decision = self.router.route(ctx)
        assert decision.target == ContactFlowRouter.PREMIUM_QUEUE

    def test_premium_routing_priority_is_1(self):
        ctx = make_ctx(customer_segment=CustomerSegment.PREMIUM)
        decision = self.router.route(ctx)
        assert decision.priority == 1

    def test_premium_overrides_dtmf(self):
        ctx = make_ctx(customer_segment=CustomerSegment.PREMIUM, dtmf_input="1")
        decision = self.router.route(ctx)
        assert decision.target == ContactFlowRouter.PREMIUM_QUEUE


# ------------------------------------------------------------------ #
# TestCallbackRouting                                                  #
# ------------------------------------------------------------------ #

class TestCallbackRouting:

    def setup_method(self):
        self.router = ContactFlowRouter()

    def test_high_queue_depth_repeat_caller_gets_callback(self):
        ctx = make_ctx(queue_depth=15, previous_contacts=2)
        decision = self.router.route(ctx)
        assert decision.target == ContactFlowRouter.CALLBACK_FLOW
        assert decision.result == ContactFlowResult.TRANSFER_TO_FLOW

    def test_high_queue_new_caller_no_callback(self):
        ctx = make_ctx(queue_depth=15, previous_contacts=0)
        decision = self.router.route(ctx)
        assert decision.target != ContactFlowRouter.CALLBACK_FLOW

    def test_low_queue_repeat_caller_no_callback(self):
        ctx = make_ctx(queue_depth=5, previous_contacts=3)
        decision = self.router.route(ctx)
        assert decision.target != ContactFlowRouter.CALLBACK_FLOW

    def test_callback_priority_is_2(self):
        ctx = make_ctx(queue_depth=15, previous_contacts=2)
        decision = self.router.route(ctx)
        assert decision.priority == 2


# ------------------------------------------------------------------ #
# TestDtmfRouting                                                      #
# ------------------------------------------------------------------ #

class TestDtmfRouting:

    def setup_method(self):
        self.router = ContactFlowRouter()

    def test_dtmf_1_routes_to_billing(self):
        ctx = make_ctx(dtmf_input="1")
        decision = self.router.route(ctx)
        assert decision.target == "billing-support"

    def test_dtmf_2_routes_to_technical(self):
        ctx = make_ctx(dtmf_input="2")
        decision = self.router.route(ctx)
        assert decision.target == "technical-support"

    def test_dtmf_3_routes_to_account(self):
        ctx = make_ctx(dtmf_input="3")
        decision = self.router.route(ctx)
        assert decision.target == "account-management"

    def test_dtmf_0_routes_to_general(self):
        ctx = make_ctx(dtmf_input="0")
        decision = self.router.route(ctx)
        assert decision.target == "general-support"

    def test_dtmf_star_routes_to_callback_flow(self):
        ctx = make_ctx(dtmf_input="*")
        decision = self.router.route(ctx)
        assert decision.target == "callback-request-flow"

    def test_unknown_dtmf_falls_through_to_default(self):
        ctx = make_ctx(dtmf_input="9")
        decision = self.router.route(ctx)
        assert decision.target == ContactFlowRouter.STANDARD_QUEUE


# ------------------------------------------------------------------ #
# TestLexIntentRouting                                                 #
# ------------------------------------------------------------------ #

class TestLexIntentRouting:

    def setup_method(self):
        self.router = ContactFlowRouter()

    def test_billing_intent_routes_to_billing(self):
        ctx = make_ctx(speech_intent="BillingEnquiry")
        decision = self.router.route(ctx)
        assert decision.target == "billing-support"

    def test_technical_intent_routes_to_technical(self):
        ctx = make_ctx(speech_intent="TechnicalIssue")
        decision = self.router.route(ctx)
        assert decision.target == "technical-support"

    def test_cancel_intent_routes_to_account(self):
        ctx = make_ctx(speech_intent="CancelService")
        decision = self.router.route(ctx)
        assert decision.target == "account-management"

    def test_unknown_intent_falls_through_to_default(self):
        ctx = make_ctx(speech_intent="UnrecognisedIntent")
        decision = self.router.route(ctx)
        assert decision.target == ContactFlowRouter.STANDARD_QUEUE


# ------------------------------------------------------------------ #
# TestDefaultRouting                                                   #
# ------------------------------------------------------------------ #

class TestDefaultRouting:

    def test_no_inputs_routes_to_standard_queue(self):
        router = ContactFlowRouter()
        ctx = make_ctx()
        decision = router.route(ctx)
        assert decision.target == ContactFlowRouter.STANDARD_QUEUE
        assert decision.result == ContactFlowResult.ROUTE_TO_QUEUE

    def test_caller_context_is_repeat_caller(self):
        ctx = make_ctx(previous_contacts=3)
        assert ctx.is_repeat_caller is True

    def test_caller_context_is_not_repeat_caller(self):
        ctx = make_ctx(previous_contacts=0)
        assert ctx.is_repeat_caller is False

    def test_premium_context_is_premium(self):
        ctx = make_ctx(customer_segment=CustomerSegment.PREMIUM)
        assert ctx.is_premium is True

    def test_dtmf_options_returns_all_keys(self):
        router = ContactFlowRouter()
        options = router.get_available_dtmf_options()
        keys = [o["key"] for o in options]
        assert "1" in keys
        assert "2" in keys
        assert "*" in keys
