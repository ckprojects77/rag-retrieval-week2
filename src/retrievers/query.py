"""Safe query processing for the Week 2 retrieval layer.

The user question is validated, normalized and analysed. Normalization only
removes invisible or control characters and extra whitespace. It never
rewrites the question or changes its meaning. Retrievers still search with the
normalized question text; the analysis fields (technology, domain, type and
search terms) are extra information for orchestration and reports.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from src.logging_utils import redact_secrets
from src.retrievers.base import validate_query
from src.retrievers.keyword import tokenize

MAX_SAFE_QUERY_PREVIEW = 200
"""Longest query text written to logs or reports."""

QUERY_TYPES: tuple[str, ...] = (
    "definition",
    "how_to",
    "comparison",
    "troubleshooting",
    "command",
    "general",
)

TECHNOLOGIES: tuple[str, ...] = (
    "docker",
    "kubernetes",
    "aws",
    "azure",
    "google_cloud",
    "linux",
    "terraform",
    "git",
    "jenkins",
)

DOMAINS: tuple[str, ...] = (
    "cloud",
    "devops",
    "containers",
    "infrastructure_as_code",
    "ci_cd",
    "linux",
    "version_control",
    "monitoring",
    "networking",
    "security",
)

STOPWORDS: frozenset[str] = frozenset(
    """
    a an the is are was were be been being am do does did doing have has had
    having can could should would will shall may might must what which who
    whom whose how why when where whether and or but if then else of to in on
    at by for with from about into over under again further once here there
    all any both each few more most other some such no nor not only own same
    so than too very just also it its this that these those i me my we our you
    your he she they them their t s d m re ve ll
    """.split()
)

_TECHNOLOGY_PATTERNS: dict[str, re.Pattern[str]] = {
    "docker": re.compile(r"\b(?:docker|dockerfile|dockerhub|docker-compose)\b", re.I),
    "kubernetes": re.compile(
        r"\b(?:kubernetes|k8s|kubectl|helm|minikube|kubelet|eks|aks|gke)\b",
        re.I,
    ),
    "aws": re.compile(
        r"\b(?:aws|ec2|s3|iam|rds|vpc|cloudwatch|cloudformation|lightsail)\b"
        r"|\broute\s*53\b",
        re.I,
    ),
    "azure": re.compile(r"\b(?:azure|az-900)\b", re.I),
    "google_cloud": re.compile(
        r"\b(?:gcp|bigquery)\b|\bgoogle\s+cloud\b|\bcloud\s+run\b", re.I
    ),
    "linux": re.compile(
        r"\b(?:linux|unix|ubuntu|debian|centos|bash|shell|chmod|grep|awk|sed"
        r"|systemctl|systemd|kernel)\b",
        re.I,
    ),
    "terraform": re.compile(
        r"\b(?:terraform|hcl|opentofu)\b|\binfrastructure\s+as\s+code\b", re.I
    ),
    "git": re.compile(
        r"\b(?:git|github|gitlab|rebase|commit|commits|branch|branches|merge)\b"
        r"|\bpull\s+request\b",
        re.I,
    ),
    "jenkins": re.compile(r"\bjenkins\b", re.I),
}

_DOMAIN_PATTERNS: dict[str, re.Pattern[str]] = {
    "cloud": re.compile(
        r"\b(?:cloud|aws|azure|gcp|ec2|s3|region|regions|serverless|vpc"
        r"|bucket|buckets)\b|\bavailability\s+zones?\b|\bgoogle\s+cloud\b",
        re.I,
    ),
    "devops": re.compile(
        r"\b(?:devops|automation|deployment|deployments|pipeline|pipelines"
        r"|docker|kubernetes|terraform|jenkins|git|monitoring)\b", re.I
    ),
    "containers": re.compile(
        r"\b(?:container|containers|docker|dockerfile|kubernetes|k8s|kubectl"
        r"|pod|pods|orchestration)\b", re.I
    ),
    "infrastructure_as_code": re.compile(
        r"\b(?:terraform|iac|hcl|opentofu)\b|\binfrastructure\s+as\s+code\b",
        re.I,
    ),
    "ci_cd": re.compile(
        r"\b(?:cicd|jenkins|pipeline|pipelines)\b|\bci/cd\b"
        r"|\bcontinuous\s+(?:integration|delivery|deployment)\b"
        r"|\bgithub\s+actions\b|\bgitlab\s+ci\b",
        re.I,
    ),
    "linux": re.compile(
        r"\b(?:linux|unix|shell|bash|chmod|grep|awk|sed|systemctl|systemd)\b",
        re.I,
    ),
    "version_control": re.compile(
        r"\b(?:git|github|gitlab|commit|commits|branch|branches|merge|rebase"
        r"|repository)\b|\bpull\s+request\b",
        re.I,
    ),
    "monitoring": re.compile(
        r"\b(?:monitoring|observability|prometheus|grafana|metrics?|logs?"
        r"|logging|alerts?|alerting|tracing|dashboard|dashboards)\b",
        re.I,
    ),
    "networking": re.compile(
        r"\b(?:network|networking|dns|tcp|udp|ip|subnet|subnets|cidr|port|ports"
        r"|http|https|firewall|route|routing|vpc)\b|\bload\s+balancer\b",
        re.I,
    ),
    "security": re.compile(
        r"\b(?:security|secure|secret|secrets|encrypt|encryption|vulnerability"
        r"|permission|permissions|iam|firewall|devsecops|authentication"
        r"|authorization|rbac|tls|certificate|certificates)\b",
        re.I,
    ),
}

_TECHNOLOGY_DOMAINS: dict[str, tuple[str, ...]] = {
    "docker": ("devops", "containers"),
    "kubernetes": ("devops", "containers"),
    "aws": ("cloud",),
    "azure": ("cloud",),
    "google_cloud": ("cloud",),
    "linux": ("devops", "linux"),
    "terraform": ("devops", "infrastructure_as_code"),
    "git": ("devops", "version_control"),
    "jenkins": ("devops", "ci_cd"),
}

_COMPARISON_RE = re.compile(
    r"\b(?:difference|differences|compare|comparison|versus|vs)\b", re.I
)
_TROUBLESHOOTING_RE = re.compile(
    r"\b(?:error|errors|fail|failed|failing|failure|broken|fix|debug"
    r"|troubleshoot|troubleshooting|issue|issues|problem|crash|crashed"
    r"|denied|timeout)\b|\bnot\s+working\b",
    re.I,
)
_DEFINITION_RE = re.compile(
    r"^\s*(?:what\s+(?:is|are|was|were|does|do)|define|definition\s+of"
    r"|meaning\s+of|explain)\b",
    re.I,
)
_HOW_TO_RE = re.compile(
    r"\b(?:how\s+to|how\s+do|how\s+can|how\s+does|steps\s+to|step\s+by\s+step"
    r"|guide)\b",
    re.I,
)
_COMMAND_RE = re.compile(
    r"\b(?:command|commands|cli|syntax|flag|flags|kubectl|docker\s+run"
    r"|chmod|git\s+commit|terraform\s+apply|terraform\s+plan)\b",
    re.I,
)


@dataclass(frozen=True)
class QueryInfo:
    """Validated query text plus deterministic analysis fields."""

    original: str
    normalized: str
    tokens: tuple[str, ...]
    search_terms: tuple[str, ...]
    technologies: tuple[str, ...]
    domains: tuple[str, ...]
    query_type: str

    @property
    def safe_for_log(self) -> str:
        """Query text with secrets removed and a short length limit."""
        redacted = redact_secrets(self.normalized)
        if len(redacted) > MAX_SAFE_QUERY_PREVIEW:
            return redacted[: MAX_SAFE_QUERY_PREVIEW - 3].rstrip() + "..."
        return redacted

    @property
    def has_secret(self) -> bool:
        """Return ``True`` when the query text contains a secret pattern."""
        return redact_secrets(self.normalized) != self.normalized

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary that never exposes a secret."""
        if self.has_secret:
            return {
                "query": self.safe_for_log,
                "query_type": self.query_type,
                "technologies": list(self.technologies),
                "domains": list(self.domains),
                "tokens": [],
                "search_terms": [],
            }
        return {
            "query": self.normalized,
            "query_type": self.query_type,
            "technologies": list(self.technologies),
            "domains": list(self.domains),
            "tokens": list(self.tokens),
            "search_terms": list(self.search_terms),
        }


def normalize_query(query: str) -> str:
    """Validate and safely normalize a question without changing its meaning.

    Extra whitespace is collapsed, zero-width characters are removed, and
    other control characters become spaces. Word order and wording stay the
    same.

    Raises:
        ValueError: For non-text input, empty input, symbol-only input or an
            over-long question.
    """
    cleaned = validate_query(query)
    characters: list[str] = []
    for character in cleaned:
        if character in "\u200b\u200c\u200d\ufeff":
            continue
        category = unicodedata.category(character)
        if category in ("Cc", "Cf"):
            characters.append(" ")
            continue
        characters.append(character)
    normalized = " ".join("".join(characters).split())
    return validate_query(normalized)


def _identify_technologies(text: str) -> tuple[str, ...]:
    found = [
        name
        for name in TECHNOLOGIES
        if _TECHNOLOGY_PATTERNS[name].search(text) is not None
    ]
    return tuple(found)


def _identify_domains(text: str, technologies: tuple[str, ...]) -> tuple[str, ...]:
    found: set[str] = set()
    for name in DOMAINS:
        if _DOMAIN_PATTERNS[name].search(text) is not None:
            found.add(name)
    for technology in technologies:
        found.update(_TECHNOLOGY_DOMAINS.get(technology, ()))
    return tuple(name for name in DOMAINS if name in found)


def _classify_query(text: str) -> str:
    if _COMPARISON_RE.search(text):
        return "comparison"
    if _TROUBLESHOOTING_RE.search(text):
        return "troubleshooting"
    if _DEFINITION_RE.search(text):
        return "definition"
    if _HOW_TO_RE.search(text):
        return "how_to"
    if _COMMAND_RE.search(text):
        return "command"
    return "general"


def _extract_terms(tokens: tuple[str, ...]) -> tuple[str, ...]:
    unique = tuple(dict.fromkeys(tokens))
    meaningful = tuple(token for token in unique if token not in STOPWORDS)
    return meaningful or unique


def process_query(query: str) -> QueryInfo:
    """Validate, normalize and analyse a user question.

    Raises:
        ValueError: For invalid query input.
    """
    normalized = normalize_query(query)
    tokens = tuple(tokenize(normalized))
    technologies = _identify_technologies(normalized)
    return QueryInfo(
        original=query,
        normalized=normalized,
        tokens=tokens,
        search_terms=_extract_terms(tokens),
        technologies=technologies,
        domains=_identify_domains(normalized, technologies),
        query_type=_classify_query(normalized),
    )


def extract_search_terms(query: str) -> tuple[str, ...]:
    """Return stopword-filtered search terms for a validated query."""
    return process_query(query).search_terms


class QueryProcessor:
    """Small reusable wrapper around :func:`process_query`."""

    def process(self, query: str) -> QueryInfo:
        """Validate, normalize and analyse a question."""
        return process_query(query)


__all__ = [
    "DOMAINS",
    "MAX_SAFE_QUERY_PREVIEW",
    "QUERY_TYPES",
    "QueryInfo",
    "QueryProcessor",
    "STOPWORDS",
    "TECHNOLOGIES",
    "extract_search_terms",
    "normalize_query",
    "process_query",
]
