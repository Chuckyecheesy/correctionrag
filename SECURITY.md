# Security policy

## Scope

PEI-RAG is designed to run entirely on one machine. In the supported configuration the only
network endpoints in the request path are:

- `http://127.0.0.1:11434` — a local Ollama daemon,
- Hugging Face, at first-run model download only (`python scripts/download_models.py`).

Any code path that reaches a hosted inference API is a bug and a security defect, not a
feature toggle. Telemetry does not exist.

## Reporting a vulnerability

**Do not open a public issue.** Use GitHub's private advisory flow:

1. Go to the repository's **Security** tab → **Advisories** → **Report a vulnerability**
   (direct link: <https://github.com/Chuckyecheesy/correctionrag/security/advisories/new>).
2. Include the affected version or commit, a minimal reproduction, and what an attacker
   gains that they do not already have.

You can expect an acknowledgement within a few days. This is a volunteer project, so please
allow reasonable time before disclosing publicly; we will credit you in the advisory unless
you prefer otherwise.

## Threat model, in brief

The interesting attacks here are against the corpus, not the host:

| Threat | Position |
|---|---|
| Prompt injection inside a retrieved document | Mitigated structurally. Injected text can drive the drafter, but it cannot produce a verbatim quote that entails its own conclusion, so it cannot pass Gate A *and* Gate B. This is why the gates must never become model judgement — the injection resistance is a property of the funnel, not of a prompt. |
| Fabricated numbers, dates, entities | Gate A: `Decimal`/atom parity against the quote, before any model is asked. |
| Plausible-but-wrong paraphrase | Gate B: entailment *and* contradiction probabilities from a local classifier. |
| Correlated blind spots between draft and critique | Drafter and critic are constrained to different model families; `build_graph` raises `ModelFamilyCollision` otherwise. |
| Corpus leakage off-machine | Nothing leaves the host. No hosted APIs, no telemetry, no crash reporting. `data/raw/`, `data/qdrant/` and benchmark outputs are git-ignored. |
| Malicious document locally imported | Out of scope: ingestion reads files you point it at, with the privileges of your user. Do not ingest untrusted archives as a privileged user. |

Fail-closed is the default: an unknown NLI label, a NaN probability, malformed critic JSON
or an ambiguous gate state all resolve to FAIL. If you find a path where uncertainty
resolves to PASS, that is a security report.

## Supported versions

Alpha. Fixes land on `main`; there are no maintained release branches yet.
