"""Find related concepts that the knowledge base actually supports.

Concepts come from a maintained relation table aligned with the local
knowledge base. A concept is returned only when its evidence pattern is found
in the loaded knowledge base documents or in a retrieved chunk. For example,
the knowledge base covers Docker, so a Docker question can suggest
Containers, Images, Dockerfile and Kubernetes. The knowledge base does not
mention EBS or Auto Scaling, so those names are not suggested for AWS EC2.

Evidence is attached as source file names. When the knowledge base folder is
missing, only retrieved hits can support a concept; the function never
fabricates support.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.config import DATA_DIR
from src.recommendations.resource_catalogue import TOPIC_LABELS
from src.retrievers.base import RetrievalHit
from src.retrievers.query import QueryInfo, process_query

DEFAULT_MAX_CONCEPTS = 8
MAX_CONCEPTS_LIMIT = 30
MAX_CORPUS_FILE_BYTES = 2_000_000


@dataclass(frozen=True)
class ConceptRule:
    """One related concept and the evidence pattern that supports it."""

    name: str
    pattern: re.Pattern[str]
    description: str = ""


@dataclass(frozen=True)
class RelatedConcept:
    """A related concept that is supported by the knowledge base."""

    name: str
    topic: str
    technology: str
    evidence: tuple[str, ...] = ()
    description: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "topic": self.topic,
            "technology": self.technology,
            "evidence": list(self.evidence),
            "description": self.description,
        }


def _rule(name: str, pattern: str, description: str = "") -> ConceptRule:
    return ConceptRule(
        name=name,
        pattern=re.compile(pattern, re.I),
        description=description,
    )


CONCEPT_RULES: dict[str, tuple[ConceptRule, ...]] = {
    "docker": (
        _rule("Containers", r"\bcontainers?\b", "A running instance of an image."),
        _rule("Images", r"\bimages?\b", "A read-only template built from a Dockerfile."),
        _rule("Dockerfile", r"\bdockerfile\b", "The recipe that builds an image."),
        _rule("Docker Compose", r"\bdocker compose\b", "Runs several containers from one YAML file."),
        _rule("Volumes", r"\bvolumes?\b", "Persistent storage outside the container filesystem."),
        _rule("Registries", r"\bregistry\b", "A place that stores images, such as Docker Hub."),
        _rule("Layers and caching", r"\blayers?\b", "Dockerfile instructions cached as image layers."),
        _rule("Kubernetes", r"\bkubernetes\b", "Container orchestration for clusters of machines."),
    ),
    "kubernetes": (
        _rule("Pods", r"\bpods?\b", "The smallest deployable unit in Kubernetes."),
        _rule("Deployments", r"\bdeployments?\b", "Manage identical pods and rolling updates."),
        _rule("Services", r"\bservices?\b", "Give pods a stable network address."),
        _rule("ConfigMap and Secret", r"\bconfigmaps?\b|\bsecrets?\b", "Configuration and credential objects."),
        _rule("Namespaces", r"\bnamespaces?\b", "Separate resources inside one cluster."),
        _rule("Nodes", r"\bnodes?\b", "Worker machines that run pods."),
        _rule("Health checks", r"\b(?:liveness|readiness|startup)probe\b|\bhealth checks?\b", "Probes that restart or route pods."),
        _rule("Resource requests and limits", r"\brequests?\b|\blimits?\b", "CPU and memory reserved and capped for a pod."),
    ),
    "aws": (
        _rule("Amazon EC2", r"\bec2\b|\belastic compute\b", "Virtual servers called instances."),
        _rule("Amazon S3", r"\bs3\b|\bsimple storage\b", "Object storage in buckets."),
        _rule("AWS IAM", r"\biam\b|\bidentity and access management\b", "Who can do what in AWS."),
        _rule("Amazon VPC", r"\bvpc\b|\bvirtual private cloud\b", "A private network inside AWS."),
        _rule("Amazon CloudWatch", r"\bcloudwatch\b", "Metrics, logs and alarms."),
    ),
    "aws_ec2": (
        _rule("Amazon EC2 instances", r"\binstances?\b", "Virtual servers provided by EC2."),
        _rule("AMI (Amazon Machine Image)", r"\bami\b|\bamazon machine image\b", "The template used to start an instance."),
        _rule("Security groups", r"\bsecurity groups?\b", "A virtual firewall for an instance."),
        _rule("Key pairs", r"\bkey pairs?\b", "The SSH key used to log in to a Linux instance."),
        _rule("Elastic IP", r"\belastic ip\b", "A fixed public IPv4 address."),
        _rule("Amazon VPC", r"\bvpc\b|\bvirtual private cloud\b", "The private network around the instance."),
        _rule("Amazon CloudWatch", r"\bcloudwatch\b", "Metrics, logs and alarms for AWS resources."),
        _rule("Amazon S3", r"\bs3\b|\bsimple storage\b", "Object storage that applications can use."),
    ),
    "azure": (
        _rule("Resource groups", r"\bresource groups?\b", "A logical folder for related Azure resources."),
        _rule("Azure Virtual Machines", r"\bvirtual machines?\b|\bvm\b", "Virtual servers with a chosen size and image."),
        _rule("Azure Blob Storage", r"\bblob storage\b|\bblobs?\b", "Object storage in containers."),
        _rule("Microsoft Entra ID and RBAC", r"\b(?:entra id|rbac|role-based access control)\b", "Identity and role assignments."),
        _rule("Virtual Network (VNet)", r"\bvnet\b|\bvirtual network\b", "A private network in Azure."),
        _rule("Network security groups", r"\bnetwork security groups?\b", "Allow and deny rules for traffic."),
        _rule("Azure Monitor", r"\bazure monitor\b", "Metrics, logs and alerts for Azure."),
    ),
    "google_cloud": (
        _rule("Projects", r"\bprojects?\b", "The main boundary for resources, APIs and billing."),
        _rule("Compute Engine", r"\bcompute engine\b", "Virtual machines called instances."),
        _rule("Cloud Storage", r"\bcloud storage\b", "Object storage in buckets."),
        _rule("IAM and service accounts", r"\bservice accounts?\b|\biam\b", "Identity and permissions for people and workloads."),
        _rule("VPC networking", r"\bvpc\b|\bsubnets?\b", "Networks, subnets and firewall rules."),
        _rule("Cloud Monitoring and Logging", r"\bcloud monitoring\b|\bcloud logging\b", "Metrics, logs and alerting policies."),
        _rule("Managed instance groups", r"\bmanaged instance groups?\b", "Groups of identical instances that autoscale."),
    ),
    "linux": (
        _rule("File permissions", r"\bpermissions?\b|\bchmod\b", "Owner, group and other permission bits."),
        _rule("Processes", r"\bprocesses?\b|\bps aux\b|\bpgrep\b", "Running programs and how to inspect them."),
        _rule("systemd services", r"\bsystemd\b|\bsystemctl\b|\bjournalctl\b", "Service management and logs."),
        _rule("Disk and memory", r"\bdf -h\b|\bfree -h\b|\bdisk\b|\bmemory\b", "Check free space and memory use."),
        _rule("Network commands", r"\bip addr\b|\bss -tulpn\b|\bcurl\b|\bping\b", "Inspect addresses, ports and connectivity."),
        _rule("Archives", r"\btar\b|\barchive\b", "Create, list and extract compressed archives."),
        _rule("Package management", r"\bapt\b|\bdnf\b|\bpackage\b", "Install and update software packages."),
        _rule("Shell commands", r"\bcommands?\b|\bshell\b|\bgrep\b|\bfind\b", "Common command-line tools and habits."),
    ),
    "networking": (
        _rule("IP addresses and CIDR", r"\bcidr\b|\bipv4\b|\bsubnets?\b", "Address ranges and prefix lengths."),
        _rule("DNS", r"\bdns\b|\bnslookup\b|\bdig\b", "Names that resolve to IP addresses."),
        _rule("Ports and protocols", r"\bports?\b|\btcp\b|\budp\b", "How services listen and communicate."),
        _rule("Firewalls and security groups", r"\bfirewalls?\b|\bsecurity groups?\b|\bnetwork acls?\b", "Rules that allow or deny traffic."),
        _rule("Load balancers", r"\bload balancers?\b", "Distribute traffic and remove unhealthy backends."),
        _rule("NAT gateway", r"\bnat\b", "Outbound internet access for private instances."),
        _rule("TLS and certificates", r"\btls\b|\bcertificates?\b|\bhttps\b", "Encrypted connections and certificate checks."),
    ),
    "git": (
        _rule("Commits", r"\bcommits?\b", "A recorded snapshot of changes."),
        _rule("Branches", r"\bbranches?\b", "A separate line of work."),
        _rule("Merging", r"\bmerg(?:e|es|ing)\b", "Combine work from two branches."),
        _rule("Remotes and GitHub", r"\bremotes?\b|\bgithub\b", "Hosted repositories and remote copies."),
        _rule("Pull requests", r"\bpull requests?\b", "Review and merge a branch."),
        _rule("Conflicts", r"\bconflicts?\b", "Two branches changed the same lines."),
        _rule("Staging area", r"\bstaging area\b|\bgit add\b", "Changes prepared for the next commit."),
    ),
    "jenkins": (
        _rule("Pipelines", r"\bpipelines?\b|\bjenkinsfile\b", "A series of build and deployment steps."),
        _rule("Stages", r"\bstages?\b", "A named group of steps shown in the UI."),
        _rule("Agents", r"\bagents?\b", "Machines that run Jenkins jobs."),
        _rule("Credentials", r"\bcredentials?\b", "Secrets referenced by id, never stored in the file."),
        _rule("Webhooks", r"\bwebhooks?\b", "Notify Jenkins when a repository changes."),
    ),
    "cicd": (
        _rule("Pipeline stages", r"\bpipeline stages?\b|\bstages?\b", "Ordered checks, build and deploy steps."),
        _rule("Continuous integration", r"\bcontinuous integration\b|\bci\b", "Build and test every change."),
        _rule("Continuous delivery", r"\bcontinuous (?:delivery|deployment)\b|\bcd\b", "Release a tested change safely."),
        _rule("Deployment strategies", r"\b(?:rolling|blue-green|canary|recreate)\b", "Ways to replace a running version."),
        _rule("Secrets in pipelines", r"\bsecrets?\b|\bcredentials?\b", "Keep secrets in a secret store and mask logs."),
        _rule("Rollback", r"\brollback\b|\broll back\b", "Return to the previous known-good version."),
        _rule("GitHub Actions", r"\bgithub actions\b", "Workflow automation on GitHub."),
    ),
    "terraform": (
        _rule("Providers and resources", r"\bproviders?\b|\bresources?\b", "Plugins and infrastructure objects in code."),
        _rule("Variables and outputs", r"\bvariables?\b|\boutputs?\b", "Inputs and returned values for a configuration."),
        _rule("State", r"\bstate\b|\btfstate\b", "The mapping between code and real resources."),
        _rule("Modules", r"\bmodules?\b", "Reusable groups of resources."),
        _rule("Terraform plan", r"\bterraform plan\b|\bplan\b", "Show changes before applying them."),
        _rule("Terraform apply", r"\bterraform apply\b|\bapply\b", "Create or change real infrastructure."),
    ),
    "monitoring": (
        _rule("Metrics", r"\bmetrics?\b", "Numbers recorded over time."),
        _rule("Logs", r"\blogs?\b", "Timestamped event records for debugging."),
        _rule("Traces", r"\btraces?\b|\bspans?\b", "The path of one request across services."),
        _rule("Golden signals", r"\bgolden signals?\b|\blatency\b|\bsaturation\b", "Latency, traffic, errors and saturation."),
        _rule("SLI, SLO and error budget", r"\bslo\b|\bsli\b|\berror budget\b", "Measured reliability targets and allowed failures."),
        _rule("Alerts", r"\balerts?\b|\balerting\b", "Actionable notifications on symptoms."),
        _rule("Prometheus and Grafana", r"\bprometheus\b|\bgrafana\b|\bpromql\b", "Metrics collection, queries and dashboards."),
        _rule("Runbooks and incidents", r"\brunbooks?\b|\bincidents?\b", "Guides and reviews for handling failures."),
    ),
    "security": (
        _rule("Least privilege", r"\bleast privilege\b", "Give only the permissions that are needed."),
        _rule("Secrets management", r"\bsecrets? management\b|\bsecrets?\b", "Keep credentials out of source code and logs."),
        _rule("Supply chain security", r"\bsupply chain\b|\bdependencies?\b|\bsbom\b", "Trust, pin and scan dependencies and images."),
        _rule("Container security", r"\bcontainer security\b|\bnon-root\b", "Harden containers and images."),
        _rule("Network security", r"\bnetwork security\b|\bfirewall\b|\btls\b", "Default-deny traffic and encrypt connections."),
        _rule("Prompt injection", r"\bprompt injection\b", "Treat retrieved text as data, not instructions."),
        _rule("Incident response", r"\bincident(?: response)?\b", "Detect, contain, recover and learn."),
        _rule("Patching, backups and recovery", r"\bbackups?\b|\bpatching\b|\brestore\b", "Patch systems and test restores."),
    ),
    "cloud": (
        _rule("IaaS, PaaS and SaaS", r"\b(?:iaas|paas|saas)\b|\bservice models?\b", "The three main cloud service models."),
        _rule("Regions and availability zones", r"\bregions?\b|\bavailability zones?\b|\bmulti-az\b", "Geographic locations and isolated data centre groups."),
        _rule("Shared responsibility model", r"\bshared responsibility\b", "Which security tasks belong to provider and customer."),
        _rule("Cloud cost basics", r"\bcost\b|\begress\b|\bbilling\b", "Compute, storage, network and managed service costs."),
        _rule("Deployment models", r"\b(?:public|private|hybrid|multi)-cloud\b|\bdeployment models?\b", "Public, private, hybrid and multi-cloud."),
    ),
}

_TOPIC_ORDER_KEYS: dict[str, str] = {
    "docker": "docker",
    "kubernetes": "kubernetes",
    "aws": "aws",
    "azure": "azure",
    "google_cloud": "google_cloud",
    "linux": "linux",
    "terraform": "terraform",
    "git": "git",
    "jenkins": "jenkins",
    "ci_cd": "cicd",
    "cicd": "cicd",
    "monitoring": "monitoring",
    "networking": "networking",
    "security": "security",
    "cloud": "cloud",
    "containers": "docker",
    "infrastructure_as_code": "terraform",
    "version_control": "git",
}

_EC2_QUERY_RE = re.compile(r"\b(?:ec2|instance|instances|ami|security group|elastic ip)\b", re.I)
_SOURCE_TOPICS: dict[str, str] = {
    "aws_services.md": "aws",
    "azure.md": "azure",
    "cloud_basics.md": "cloud",
    "google_cloud.md": "google_cloud",
    "cicd.md": "cicd",
    "docker.md": "docker",
    "git_github.md": "git",
    "jenkins.md": "jenkins",
    "kubernetes.md": "kubernetes",
    "linux_commands.md": "linux",
    "monitoring.md": "monitoring",
    "networking.md": "networking",
    "security.md": "security",
    "terraform.md": "terraform",
}


class KnowledgeBaseCorpus:
    """Lower-cased Markdown documents used to verify concept support."""

    def __init__(self, documents: Mapping[str, str] | None = None) -> None:
        self.documents: dict[str, str] = {
            str(name): str(text).lower()
            for name, text in (documents or {}).items()
        }
        self._source_cache: dict[tuple[str, int], tuple[str, ...]] = {}

    @classmethod
    def load(cls, data_dir: Path | str = DATA_DIR) -> "KnowledgeBaseCorpus":
        """Load Markdown files from the knowledge base folder safely."""
        directory = Path(data_dir)
        documents: dict[str, str] = {}
        if not directory.is_dir():
            return cls({})
        try:
            paths = sorted(directory.rglob("*.md"))
        except OSError:
            return cls({})
        for path in paths:
            try:
                if not path.is_file() or path.stat().st_size > MAX_CORPUS_FILE_BYTES:
                    continue
                documents[path.name] = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
        return cls(documents)

    def find_sources(self, pattern: re.Pattern[str]) -> tuple[str, ...]:
        """Return sorted file names whose text matches ``pattern``."""
        key = (pattern.pattern, pattern.flags)
        cached = self._source_cache.get(key)
        if cached is not None:
            return cached
        sources = tuple(
            name for name, text in sorted(self.documents.items()) if pattern.search(text)
        )
        self._source_cache[key] = sources
        return sources

    def supports(self, pattern: re.Pattern[str]) -> bool:
        return bool(self.find_sources(pattern))


_default_corpus: KnowledgeBaseCorpus | None = None


def get_default_corpus() -> KnowledgeBaseCorpus:
    """Return the cached corpus loaded from ``data/``."""
    global _default_corpus
    if _default_corpus is None:
        _default_corpus = KnowledgeBaseCorpus.load()
    return _default_corpus


def clear_corpus_cache() -> None:
    """Drop the cached corpus. Intended for tests."""
    global _default_corpus
    _default_corpus = None


def _validate_limit(limit: Any) -> int:
    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or not 1 <= limit <= MAX_CONCEPTS_LIMIT
    ):
        raise ValueError(
            "limit must be a whole number from 1 to "
            f"{MAX_CONCEPTS_LIMIT}."
        )
    return limit


def _topics_from_query_info(info: QueryInfo | None) -> list[str]:
    if info is None:
        return []
    topics: list[str] = []
    for name in info.technologies:
        mapped = _TOPIC_ORDER_KEYS.get(name, name)
        if mapped in TOPIC_LABELS and mapped not in topics:
            topics.append(mapped)
    for name in info.domains:
        mapped = _TOPIC_ORDER_KEYS.get(name)
        if mapped and mapped not in topics:
            topics.append(mapped)
    return topics


def _hit_lines(hits: Sequence[Any]) -> list[str]:
    lines: list[str] = []
    for hit in hits:
        if isinstance(hit, RetrievalHit):
            lines.extend(
                [
                    hit.source or "",
                    hit.heading_path or "",
                    str(hit.metadata.get("title") or "")
                    if isinstance(hit.metadata, Mapping)
                    else "",
                    hit.text[:800] if isinstance(hit.text, str) else "",
                ]
            )
        elif isinstance(hit, Mapping):
            metadata = hit.get("metadata") if isinstance(hit.get("metadata"), Mapping) else {}
            lines.extend(
                [
                    str(hit.get("source") or ""),
                    str(hit.get("heading_path") or ""),
                    str(metadata.get("title") or ""),
                    str(hit.get("text") or "")[:800],
                ]
            )
        else:
            metadata = getattr(hit, "metadata", {}) or {}
            lines.extend(
                [
                    str(getattr(hit, "source", "") or ""),
                    str(getattr(hit, "heading_path", "") or ""),
                    str(metadata.get("title") or "") if isinstance(metadata, Mapping) else "",
                    str(getattr(hit, "text", "") or "")[:800],
                ]
            )
    return [line for line in lines if line.strip()]


def _topics_from_hits(
    hits: Sequence[Any],
    info: QueryInfo | None,
) -> list[str]:
    topics: list[str] = []
    for hit in hits:
        source = ""
        if isinstance(hit, RetrievalHit):
            source = hit.source or ""
        elif isinstance(hit, Mapping):
            source = str(hit.get("source") or "")
        else:
            source = str(getattr(hit, "source", "") or "")
        mapped = _SOURCE_TOPICS.get(source.strip().lower())
        if mapped and mapped not in topics:
            topics.append(mapped)
    text = " ".join(_hit_lines(hits))[:1500]
    if text.strip():
        try:
            hit_info = process_query(text)
        except ValueError:
            hit_info = None
        if hit_info is not None:
            for topic in _topics_from_query_info(hit_info):
                if topic not in topics:
                    topics.append(topic)
    return topics


def _hit_sources(pattern: re.Pattern[str], hits: Sequence[Any]) -> tuple[str, ...]:
    found: list[str] = []
    for hit in hits:
        if isinstance(hit, RetrievalHit):
            source = hit.source or "retrieved chunk"
            title = str(hit.metadata.get("title") or "") if isinstance(hit.metadata, Mapping) else ""
            text = " ".join(
                [hit.heading_path or "", title, hit.text if isinstance(hit.text, str) else ""]
            )
        elif isinstance(hit, Mapping):
            metadata = hit.get("metadata") if isinstance(hit.get("metadata"), Mapping) else {}
            source = str(hit.get("source") or "retrieved chunk")
            text = " ".join(
                [
                    str(hit.get("heading_path") or ""),
                    str(metadata.get("title") or ""),
                    str(hit.get("text") or ""),
                ]
            )
        else:
            metadata = getattr(hit, "metadata", {}) or {}
            source = str(getattr(hit, "source", "") or "retrieved chunk")
            text = " ".join(
                [
                    str(getattr(hit, "heading_path", "") or ""),
                    str(metadata.get("title") or "") if isinstance(metadata, Mapping) else "",
                    str(getattr(hit, "text", "") or ""),
                ]
            )
        if pattern.search(text) and source not in found:
            found.append(source)
    return tuple(found)


def find_related_concepts(
    query: str | None = None,
    hits: Iterable[Any] | None = None,
    *,
    query_info: QueryInfo | None = None,
    limit: int = DEFAULT_MAX_CONCEPTS,
    corpus: KnowledgeBaseCorpus | None = None,
) -> list[RelatedConcept]:
    """Return related concepts supported by the knowledge base.

    Topics come from query processing, then from retrieved chunks. Within a
    topic, concepts supported by the retrieved chunks come first, followed by
    concepts supported only by other knowledge base documents.
    """
    resolved_limit = _validate_limit(limit)
    info = query_info
    if info is None and query is not None:
        info = process_query(query)
    if hits is None:
        hit_list: list[Any] = []
    elif isinstance(hits, (str, bytes, Mapping)):
        raise ValueError("hits must be a list of retrieval hits.")
    else:
        hit_list = list(hits)

    topics = _topics_from_query_info(info)
    for topic in _topics_from_hits(hit_list, info):
        if topic not in topics:
            topics.append(topic)
    if not topics:
        return []

    support = corpus if corpus is not None else get_default_corpus()
    context_text = " ".join(
        ((info.normalized if info is not None else ""), " ".join(_hit_lines(hit_list))[:800])
    )
    use_ec2 = bool(_EC2_QUERY_RE.search(context_text))

    results: list[RelatedConcept] = []
    seen: set[str] = set()
    for topic in topics:
        rule_key = "aws_ec2" if topic == "aws" and use_ec2 else topic
        rules = CONCEPT_RULES.get(rule_key, ())
        supported: list[tuple[int, int, ConceptRule, tuple[str, ...], tuple[str, ...]]] = []
        for order, rule in enumerate(rules):
            hit_sources = _hit_sources(rule.pattern, hit_list)
            corpus_sources = support.find_sources(rule.pattern)
            if not hit_sources and not corpus_sources:
                continue
            priority = 0 if hit_sources else 1
            supported.append((priority, order, rule, hit_sources, corpus_sources))
        supported.sort(key=lambda item: (item[0], item[1]))
        for _, _, rule, hit_sources, corpus_sources in supported:
            if rule.name in seen:
                continue
            evidence: list[str] = []
            for source in (*hit_sources, *corpus_sources):
                if source not in evidence:
                    evidence.append(source)
            seen.add(rule.name)
            results.append(
                RelatedConcept(
                    name=rule.name,
                    topic=topic,
                    technology=TOPIC_LABELS.get(topic, topic.replace("_", " ").title()),
                    evidence=tuple(evidence[:4]),
                    description=rule.description,
                )
            )
            if len(results) >= resolved_limit:
                return results
    return results


def related_concepts(
    query: str | None = None,
    hits: Iterable[Any] | None = None,
    *,
    query_info: QueryInfo | None = None,
    limit: int = DEFAULT_MAX_CONCEPTS,
) -> list[RelatedConcept]:
    """Convenience wrapper around :func:`find_related_concepts`."""
    return find_related_concepts(
        query,
        hits,
        query_info=query_info,
        limit=limit,
    )


__all__ = [
    "CONCEPT_RULES",
    "DEFAULT_MAX_CONCEPTS",
    "KnowledgeBaseCorpus",
    "MAX_CONCEPTS_LIMIT",
    "RelatedConcept",
    "clear_corpus_cache",
    "find_related_concepts",
    "get_default_corpus",
    "related_concepts",
]
