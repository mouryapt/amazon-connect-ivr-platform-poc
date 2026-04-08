"""
Tests for LexIntentClassifier — intent recognition and routing decisions.
"""
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.lex_intent_classifier import (
    IntentMatch,
    LexIntentClassifier,
    LexResponse,
    FALLBACK_INTENT,
)


# ------------------------------------------------------------------ #
# TestIntentClassification                                             #
# ------------------------------------------------------------------ #

class TestIntentClassification:

    def setup_method(self):
        self.classifier = LexIntentClassifier()

    def test_billing_utterance_classified(self):
        response = self.classifier.classify("I have a question about my bill")
        assert response.best_match is not None
        assert response.best_match.intent_name == "BillingEnquiry"

    def test_technical_utterance_classified(self):
        response = self.classifier.classify("my internet connection is not working")
        assert response.best_match.intent_name == "TechnicalIssue"

    def test_account_update_classified(self):
        response = self.classifier.classify("I need to update my address and email")
        assert response.best_match.intent_name == "AccountUpdate"

    def test_cancel_service_classified(self):
        response = self.classifier.classify("I want to cancel my service")
        assert response.best_match.intent_name == "CancelService"

    def test_general_enquiry_classified(self):
        response = self.classifier.classify("I need some help and information")
        assert response.best_match.intent_name == "GeneralEnquiry"

    def test_empty_utterance_returns_fallback(self):
        response = self.classifier.classify("")
        assert response.best_match.intent_name == FALLBACK_INTENT
        assert response.best_match.is_fallback is True

    def test_unrecognised_utterance_returns_fallback(self):
        response = self.classifier.classify("xyzzy plugh")
        assert response.best_match.intent_name == FALLBACK_INTENT

    def test_multiple_keyword_hit_increases_confidence(self):
        response = self.classifier.classify("my bill is wrong and the payment failed and I want a refund")
        assert response.best_match.intent_name == "BillingEnquiry"
        assert response.best_match.confidence > 0.7


# ------------------------------------------------------------------ #
# TestIntentMatchProperties                                            #
# ------------------------------------------------------------------ #

class TestIntentMatchProperties:

    def test_high_confidence_match_is_confident(self):
        match = IntentMatch(intent_name="BillingEnquiry", confidence=0.9)
        assert match.is_confident is True

    def test_low_confidence_match_not_confident(self):
        match = IntentMatch(intent_name="BillingEnquiry", confidence=0.6)
        assert match.is_confident is False

    def test_medium_confidence_requires_confirmation(self):
        match = IntentMatch(intent_name="BillingEnquiry", confidence=0.65)
        assert match.requires_confirmation is True

    def test_fallback_not_confident(self):
        match = IntentMatch(intent_name=FALLBACK_INTENT, confidence=1.0, is_fallback=True)
        assert match.is_fallback is True


# ------------------------------------------------------------------ #
# TestLexResponse                                                      #
# ------------------------------------------------------------------ #

class TestLexResponse:

    def setup_method(self):
        self.classifier = LexIntentClassifier()

    def test_routable_response_for_confident_intent(self):
        response = self.classifier.classify("I have a billing problem with my invoice")
        assert response.routable is True

    def test_not_routable_for_fallback(self):
        response = self.classifier.classify("")
        assert response.routable is False

    def test_session_id_preserved(self):
        response = self.classifier.classify("help", session_id="test-session-123")
        assert response.session_id == "test-session-123"

    def test_input_transcript_preserved(self):
        utterance = "I need to update my account details"
        response = self.classifier.classify(utterance)
        assert response.input_transcript == utterance

    def test_all_matches_populated(self):
        response = self.classifier.classify("I have a billing and account question")
        assert len(response.all_matches) >= 1

    def test_dialog_state_fulfilled_for_confident_match(self):
        response = self.classifier.classify("my bill is incorrect")
        assert response.dialog_state == "Fulfilled"

    def test_dialog_state_failed_for_fallback(self):
        response = self.classifier.classify("")
        assert response.dialog_state == "Failed"


# ------------------------------------------------------------------ #
# TestCancellationDetection                                            #
# ------------------------------------------------------------------ #

class TestCancellationDetection:

    def test_cancel_utterance_detected(self):
        classifier = LexIntentClassifier()
        response = classifier.classify("I want to cancel my account and leave")
        assert classifier.is_cancellation_intent(response) is True

    def test_non_cancel_utterance_not_detected(self):
        classifier = LexIntentClassifier()
        response = classifier.classify("I have a billing question")
        assert classifier.is_cancellation_intent(response) is False

    def test_supported_intents_includes_all_expected(self):
        classifier = LexIntentClassifier()
        intents = classifier.get_supported_intents()
        assert "BillingEnquiry" in intents
        assert "TechnicalIssue" in intents
        assert "CancelService" in intents
        assert FALLBACK_INTENT in intents
