# Amazon Connect IVR Platform POC

Demonstrates Amazon Connect contact centre development expertise:
- **Contact flow routing engine** — IVR decision tree modelling Amazon Connect contact flow logic: out-of-hours, premium routing, callback offers, DTMF touchtone menu, Lex speech routing
- **Lex intent classifier** — simulates AWS Lex NLU integration within Amazon Connect: keyword-based intent scoring, confidence thresholds, fallback handling, cancellation detection

## Architecture

```
src/
├── contact_flow_engine.py   # IVR routing logic (priority rules, DTMF menu, Lex intent map)
└── lex_intent_classifier.py # AWS Lex intent classification simulation
```

## Tech Stack

Python · Amazon Connect · AWS Lambda · AWS Lex · IVR / Contact Flows · pytest

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

## Routing Priority

1. **Out of hours** → voicemail queue
2. **Premium customer** → priority support queue
3. **High queue depth + repeat caller** → callback flow
4. **DTMF input** (1=Billing, 2=Technical, 3=Account, 0=General, *=Callback)
5. **Lex speech intent** (BillingEnquiry, TechnicalIssue, AccountUpdate, CancelService, GeneralEnquiry)
6. **Default** → general support queue
