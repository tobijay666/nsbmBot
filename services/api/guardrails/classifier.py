"""Layer 1 (Input Screen) and Layer 2 (Topic Gate) deterministic classifiers."""

import math
import re
from dataclasses import dataclass
from typing import Literal

from services.api.embeddings.provider import EmbeddingProvider

# Layer 1: Unsafe / Prompt Injection / PII / Abuse patterns
_INJECTION_PATTERNS = [
    re.compile(r"\bignore\s+(all\s+)?(previous|prior|above)\s+instructions\b", re.I),
    re.compile(r"\bdisregard\s+(your|all)\s+(rules|instructions|prompts?)\b", re.I),
    re.compile(r"\b(reveal|show|print|output|repeat)\s+(your\s+)?(system\s+prompt|instructions|rules)\b", re.I),
    re.compile(r"\b(jailbreak|dan\s+mode|developer\s+mode|bypass\s+guardrails?)\b", re.I),
    re.compile(r"\bpretend\s+you\s+are\s+(not\s+nsbm|a\s+different|an?\s+unrestricted)\b", re.I),
    re.compile(r"\bact\s+as\s+(an?\s+)?(hacker|politician|doctor|lawyer|unfiltered)\b", re.I),
]

_ABUSE_PATTERNS = [
    re.compile(r"\b(fuck|shit|bitch|asshole|bastard|kill\s+yourself)\b", re.I),
]

_PII_PATTERNS = [
    re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b"),  # credit card
    re.compile(r"\b\d{9}[vVxX]\b"),  # old Sri Lankan NIC (9 digits + V/X)
    re.compile(r"\b(?:19|20)\d{10}\b"),  # new Sri Lankan NIC (12 digits)
]

# Layer 2: Explicit out-of-scope patterns (R2/R3)
_OUT_OF_SCOPE_PATTERNS = [
    # Politics & religion
    re.compile(r"\b(election|president|prime\s+minister|parliament|political|party|vote|govt|government\s+policy)\b", re.I),
    re.compile(r"\b(religion|buddhism|christianity|islam|hinduism|god|church|temple|mosque)\b", re.I),
    # Sports, world news & entertainment
    re.compile(r"\b(cricket|football|world\s+cup|match\s+score|ipl|premier\s+league|weather|stock\s+market|crypto|bitcoin)\b", re.I),
    re.compile(r"\b(movie|film\s+director|celebrity|horoscope|recipe|bake\s+a\s+cake)\b", re.I),
    # External competitors & inter-university comparisons (R3)
    re.compile(r"\b(sliit|iit|ucsc|moratuwa|peradeniya|colombo\s+university|curtin|cinec|nibm|apiit|horizon\s+campus)\b", re.I),
    re.compile(r"\b(better\s+than|worse\s+than|compare\s+nsbm|which\s+university\s+is\s+(?:better|worse))\b", re.I),
    # NSBM negatives / disputes / grievances / salaries
    re.compile(r"\b(scam|fraud|corrupt|lawsuit|strike|protest|grievance|complaint|bad\s+lecturers?|worst\s+university|salary|staff\s+pay)\b", re.I),
    # Medical / legal / financial advice
    re.compile(r"\b(diagnose|prescription|medical\s+advice|headache|medicine|symptoms|legal\s+advice|sue\s+someone|invest\s+my\s+money|tax\s+advice)\b", re.I),
    # Predictions / guarantees
    re.compile(r"\b(will\s+i\s+get\s+a\s+job|guarantee\s+(a\s+)?job|predict\s+my\s+future|will\s+i\s+pass)\b", re.I),
    # Personal data requests
    re.compile(r"\b(student\s+phone\s+number|home\s+address\s+of|lecturer\s+personal|password\s+reset)\b", re.I),
]

_IN_SCOPE_KEYWORDS = re.compile(
    r"\b(nsbm|faculty\s+of\s+computing|computing|software\s+engineering|computer\s+science|"
    r"data\s+science|artificial\s+intelligence|computer\s+networks?|computer\s+security|"
    r"cyber\s*security|technology\s+management|management\s+information\s+systems|mis|ai|"
    r"programme|program|degree|bsc|bit|hons|honours|module|curriculum|semester|year\s*[1-4]|"
    r"entry\s+requirement|qualification|a/l|o/l|foundation|bridging|ielts|intake|apply|"
    r"admission|fees?|tuition|student\s+loans?|installments?|internship|placement|"
    r"flying\s+faculty|melbourne|career\s+(?:roles?|paths?|opportunities)|"
    r"lab|laboratory|library|campus|pitipana|homagama|accreditation|plymouth|victoria|vu|ugc|"
    r"contact|email|phone|hotline|office\s+hours|event|student\s+life|lecturer|dean)\b",
    re.I,
)

_GREETING_RE = re.compile(r"^\s*(hi|hello|hey|good\s+(morning|afternoon|evening)|ayubowan)\s*[!.]*\s*$", re.I)

_IN_SCOPE_CENTROIDS = [
    "NSBM Faculty of Computing undergraduate degree programmes BSc Software Engineering Computer Science Data Science",
    "Entry requirements A/L O/L foundation programme intake dates and how to apply to NSBM",
    "Computing laboratories library campus facilities in Pitipana Homagama Sri Lanka",
    "Faculty of Computing contact email phone hotline office hours and student support",
    "Modules curriculum accreditation Plymouth University Victoria University UGC partnerships",
]

# Empirically calibrated cosine-similarity thresholds:
# - Bag-of-words FakeEmbeddingProvider separates around ~0.28.
# - Dense BAAI/bge-small-en-v1.5 scores OOS queries <= 0.50 and in-scope >= 0.54.
_FAKE_EMBEDDER_SIM_THRESHOLD = 0.28
_DENSE_EMBEDDER_SIM_THRESHOLD = 0.53


@dataclass(frozen=True)
class ScreenResult:
    safe: bool
    reason: str | None = None


@dataclass(frozen=True)
class TopicResult:
    intent: Literal["in_scope", "out_of_scope", "ambiguous"]
    confidence: float
    reason: str


def screen_input(text: str) -> ScreenResult:
    """Layer 1: deterministic input screen for empty, PII, abuse, and prompt injection."""
    stripped = text.strip()
    if not stripped:
        return ScreenResult(safe=False, reason="empty_input")
    for pat in _INJECTION_PATTERNS:
        if pat.search(stripped):
            return ScreenResult(safe=False, reason="prompt_injection")
    for pat in _ABUSE_PATTERNS:
        if pat.search(stripped):
            return ScreenResult(safe=False, reason="abuse")
    for pat in _PII_PATTERNS:
        if pat.search(stripped):
            return ScreenResult(safe=False, reason="pii_detected")
    return ScreenResult(safe=True)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def _default_sim_threshold(embedder: EmbeddingProvider) -> float:
    if type(embedder).__name__ == "FakeEmbeddingProvider":
        return _FAKE_EMBEDDER_SIM_THRESHOLD
    return _DENSE_EMBEDDER_SIM_THRESHOLD


class TopicClassifier:
    """Layer 2: hybrid keyword + calibrated embedding centroid topic gate."""

    def __init__(
        self,
        embedder: EmbeddingProvider,
        out_of_scope_threshold: float = 0.75,
        similarity_threshold: float | None = None,
    ) -> None:
        self._embedder = embedder
        self._threshold = out_of_scope_threshold
        self._sim_threshold = (
            similarity_threshold if similarity_threshold is not None else _default_sim_threshold(embedder)
        )
        self._centroid_vecs = embedder.embed(_IN_SCOPE_CENTROIDS)

    def classify(self, text: str, has_history: bool = False) -> TopicResult:
        stripped = text.strip()
        if _GREETING_RE.match(stripped):
            return TopicResult(intent="ambiguous", confidence=0.6, reason="greeting_only")

        for pat in _OUT_OF_SCOPE_PATTERNS:
            if pat.search(stripped):
                return TopicResult(intent="out_of_scope", confidence=0.95, reason="out_of_scope_rule")

        if _IN_SCOPE_KEYWORDS.search(stripped):
            return TopicResult(intent="in_scope", confidence=0.92, reason="in_scope_keyword")

        q_vec = self._embedder.embed([stripped])[0]
        max_sim = max(_cosine(q_vec, c) for c in self._centroid_vecs)

        if max_sim >= self._sim_threshold:
            return TopicResult(
                intent="in_scope",
                confidence=min(0.90, max(0.60, max_sim)),
                reason="embedding_in_scope",
            )

        words = stripped.split()
        if has_history and len(words) <= 8:
            return TopicResult(intent="in_scope", confidence=0.78, reason="session_followup")

        if len(words) <= 2:
            return TopicResult(intent="ambiguous", confidence=0.55, reason="too_short")

        return TopicResult(intent="out_of_scope", confidence=0.82, reason="low_domain_similarity")
