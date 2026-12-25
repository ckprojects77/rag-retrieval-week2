"""Maintained catalogue of verified learning resources.

Every URL below points to official product documentation or a maintained
learning resource from the vendor or project that owns the technology. The
catalogue is static: user input and language-model output never create a
resource URL. :func:`validate_resource_url` enforces HTTPS, rejects
credentials and ports, and allows only the approved documentation domains.

Add a resource only after opening the page and confirming the link. Keep the
technology name in line with the knowledge base topic names.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable
from urllib.parse import urlsplit

ALLOWED_RESOURCE_DOMAINS: frozenset[str] = frozenset(
    {
        "aws.amazon.com",
        "cheatsheetseries.owasp.org",
        "cloud.google.com",
        "developer.hashicorp.com",
        "developer.mozilla.org",
        "docs.aws.amazon.com",
        "docs.docker.com",
        "docs.github.com",
        "git-scm.com",
        "grafana.com",
        "kubernetes.io",
        "learn.microsoft.com",
        "man7.org",
        "opentelemetry.io",
        "owasp.org",
        "prometheus.io",
        "sre.google",
        "www.cisa.gov",
        "www.cloudflare.com",
        "www.freedesktop.org",
        "www.gnu.org",
        "www.jenkins.io",
        "www.rfc-editor.org",
    }
)
"""Official documentation domains allowed in the resource catalogue."""

TOPIC_LABELS: dict[str, str] = {
    "cloud": "Cloud Computing",
    "aws": "AWS",
    "azure": "Azure",
    "google_cloud": "Google Cloud",
    "linux": "Linux",
    "networking": "Networking",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "git": "Git and GitHub",
    "jenkins": "Jenkins",
    "cicd": "CI/CD",
    "terraform": "Terraform",
    "monitoring": "Monitoring",
    "security": "Security",
}

LEARNING_LEVELS: tuple[str, ...] = ("Beginner", "Intermediate", "Advanced")


def validate_resource_url(url: Any) -> str:
    """Validate a catalogue URL and return it without surrounding spaces.

    Raises:
        ValueError: If the URL is not text, is not HTTPS, holds credentials
            or a custom port, has control characters, or uses a domain that
            is not in :data:`ALLOWED_RESOURCE_DOMAINS`.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("A resource URL must be non-empty text.")
    cleaned = url.strip()
    if any(ord(character) < 32 for character in cleaned):
        raise ValueError("A resource URL must not contain control characters.")
    if any(character.isspace() for character in cleaned):
        raise ValueError("A resource URL must not contain whitespace.")
    if "\\" in cleaned:
        raise ValueError("A resource URL must not contain backslashes.")
    parsed = urlsplit(cleaned)
    if parsed.scheme != "https":
        raise ValueError("Resource URLs must use https.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Resource URLs must not contain credentials.")
    if parsed.port not in (None, 443):
        raise ValueError("Resource URLs must not use a custom port.")
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_RESOURCE_DOMAINS:
        raise ValueError(
            f"Resource URL host {host!r} is not in the approved "
            "documentation domain list."
        )
    return cleaned


@dataclass(frozen=True)
class ResourceCatalogueEntry:
    """One verified catalogue entry."""

    topic: str
    name: str
    technology: str
    level: str
    url: str
    description: str

    def __post_init__(self) -> None:
        if self.topic not in TOPIC_LABELS:
            raise ValueError(f"Unknown resource topic {self.topic!r}.")
        if self.level not in LEARNING_LEVELS:
            raise ValueError(f"Unknown learning level {self.level!r}.")
        if not self.name.strip() or not self.description.strip():
            raise ValueError("A resource needs a name and a description.")
        object.__setattr__(self, "url", validate_resource_url(self.url))


def _entry(
    topic: str,
    name: str,
    level: str,
    url: str,
    description: str,
) -> ResourceCatalogueEntry:
    return ResourceCatalogueEntry(
        topic=topic,
        name=name,
        technology=TOPIC_LABELS[topic],
        level=level,
        url=url,
        description=description,
    )


RESOURCE_CATALOGUE: tuple[ResourceCatalogueEntry, ...] = (
    # Cloud Computing
    _entry(
        "cloud",
        "What is Cloud Computing?",
        "Beginner",
        "https://aws.amazon.com/what-is-cloud-computing/",
        "AWS explains cloud computing, service models and deployment models in plain language.",
    ),
    _entry(
        "cloud",
        "What is cloud computing? (Google Cloud)",
        "Beginner",
        "https://cloud.google.com/learn/what-is-cloud-computing",
        "Google Cloud introduction to cloud concepts, benefits and common service models.",
    ),
    _entry(
        "cloud",
        "Azure fundamentals learning path",
        "Beginner",
        "https://learn.microsoft.com/en-us/training/paths/azure-fundamentals/",
        "Microsoft Learn path covering cloud concepts, Azure architecture and management.",
    ),
    _entry(
        "cloud",
        "AWS Well-Architected Framework",
        "Intermediate",
        "https://docs.aws.amazon.com/wellarchitected/latest/framework/welcome.html",
        "Design principles and best practices for reliable, secure and cost-aware cloud workloads.",
    ),
    _entry(
        "cloud",
        "What is the shared responsibility model?",
        "Beginner",
        "https://www.cloudflare.com/learning/cloud/what-is-the-shared-responsibility-model/",
        "Cloudflare explains which security tasks belong to the provider and which belong to the customer.",
    ),
    # AWS
    _entry(
        "aws",
        "Amazon EC2 User Guide",
        "Beginner",
        "https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/concepts.html",
        "Official guide to EC2 instances, AMIs, instance types, key pairs and security groups.",
    ),
    _entry(
        "aws",
        "Amazon S3 User Guide",
        "Beginner",
        "https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html",
        "Official guide to buckets, objects, storage classes, versioning and bucket policies.",
    ),
    _entry(
        "aws",
        "AWS Identity and Access Management User Guide",
        "Beginner",
        "https://docs.aws.amazon.com/IAM/latest/UserGuide/introduction.html",
        "Users, groups, roles, policies and the principle of least privilege in AWS IAM.",
    ),
    _entry(
        "aws",
        "Amazon VPC User Guide",
        "Intermediate",
        "https://docs.aws.amazon.com/vpc/latest/userguide/what-is-amazon-vpc.html",
        "Official guide to VPCs, subnets, route tables, internet gateways and NAT gateways.",
    ),
    _entry(
        "aws",
        "Amazon CloudWatch User Guide",
        "Beginner",
        "https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/WhatIsCloudWatch.html",
        "Official guide to CloudWatch metrics, logs, alarms and dashboards.",
    ),
    # Azure
    _entry(
        "azure",
        "Azure Resource Manager overview",
        "Beginner",
        "https://learn.microsoft.com/en-us/azure/azure-resource-manager/management/overview",
        "Tenants, subscriptions, resource groups and the control layer that manages Azure resources.",
    ),
    _entry(
        "azure",
        "Azure Virtual Machines overview",
        "Beginner",
        "https://learn.microsoft.com/en-us/azure/virtual-machines/overview",
        "Official overview of Azure virtual machines, sizes, images and managed disks.",
    ),
    _entry(
        "azure",
        "Azure Blob Storage introduction",
        "Beginner",
        "https://learn.microsoft.com/en-us/azure/storage/blobs/storage-blobs-introduction",
        "Official introduction to storage accounts, containers, blobs and access tiers.",
    ),
    _entry(
        "azure",
        "Azure role-based access control overview",
        "Intermediate",
        "https://learn.microsoft.com/en-us/azure/role-based-access-control/overview",
        "Role definitions, role assignments, scopes and managed identities in Microsoft Entra ID.",
    ),
    _entry(
        "azure",
        "Azure Virtual Network overview",
        "Intermediate",
        "https://learn.microsoft.com/en-us/azure/virtual-network/virtual-networks-overview",
        "Official overview of VNets, subnets, network security groups and load balancing.",
    ),
    _entry(
        "azure",
        "Azure Monitor overview",
        "Beginner",
        "https://learn.microsoft.com/en-us/azure/azure-monitor/overview",
        "Metrics, logs, alerts and action groups in Azure Monitor.",
    ),
    # Google Cloud
    _entry(
        "google_cloud",
        "Compute Engine overview",
        "Beginner",
        "https://cloud.google.com/compute/docs/overview",
        "Official overview of Compute Engine instances, machine types, images and persistent disks.",
    ),
    _entry(
        "google_cloud",
        "Cloud Storage overview",
        "Beginner",
        "https://cloud.google.com/storage/docs/introduction",
        "Buckets, objects, storage classes, lifecycle rules and uniform bucket-level access.",
    ),
    _entry(
        "google_cloud",
        "Identity and Access Management overview",
        "Intermediate",
        "https://cloud.google.com/iam/docs/overview",
        "Members, roles, service accounts and workload identity in Google Cloud IAM.",
    ),
    _entry(
        "google_cloud",
        "VPC networking overview",
        "Intermediate",
        "https://cloud.google.com/vpc/docs/overview",
        "VPC networks, subnets, firewall rules, Cloud NAT and load balancing.",
    ),
    _entry(
        "google_cloud",
        "Cloud Monitoring overview",
        "Beginner",
        "https://cloud.google.com/monitoring/docs/monitoring-overview",
        "Metrics, dashboards, alerting policies and uptime checks in Cloud Monitoring.",
    ),
    # Docker
    _entry(
        "docker",
        "Docker Get Started",
        "Beginner",
        "https://docs.docker.com/get-started/",
        "Official beginner guide to Docker images, containers and the basic workflow.",
    ),
    _entry(
        "docker",
        "Dockerfile reference",
        "Intermediate",
        "https://docs.docker.com/reference/dockerfile/",
        "Official reference for Dockerfile instructions such as FROM, RUN, COPY and CMD.",
    ),
    _entry(
        "docker",
        "Docker Compose documentation",
        "Intermediate",
        "https://docs.docker.com/compose/",
        "Official guide to defining and running multi-container applications with Compose.",
    ),
    _entry(
        "docker",
        "Docker volumes documentation",
        "Intermediate",
        "https://docs.docker.com/engine/storage/volumes/",
        "How Docker volumes keep data outside the container filesystem.",
    ),
    _entry(
        "docker",
        "Docker build best practices",
        "Advanced",
        "https://docs.docker.com/build/building/best-practices/",
        "Layer caching, small base images and image hygiene for production images.",
    ),
    # Kubernetes
    _entry(
        "kubernetes",
        "Kubernetes concepts",
        "Beginner",
        "https://kubernetes.io/docs/concepts/",
        "Official starting point for Kubernetes objects, clusters and architecture.",
    ),
    _entry(
        "kubernetes",
        "Kubernetes tutorials",
        "Beginner",
        "https://kubernetes.io/docs/tutorials/",
        "Hands-on official tutorials for pods, deployments and services.",
    ),
    _entry(
        "kubernetes",
        "Kubernetes Pods",
        "Beginner",
        "https://kubernetes.io/docs/concepts/workloads/pods/",
        "Official guide to pods, shared networking and pod lifecycle.",
    ),
    _entry(
        "kubernetes",
        "Kubernetes Deployments",
        "Intermediate",
        "https://kubernetes.io/docs/concepts/workloads/controllers/deployment/",
        "Rolling updates, replica management and rollback with Deployments.",
    ),
    _entry(
        "kubernetes",
        "Kubernetes Services",
        "Intermediate",
        "https://kubernetes.io/docs/concepts/services-networking/service/",
        "ClusterIP, NodePort and LoadBalancer services and how they select pods.",
    ),
    _entry(
        "kubernetes",
        "Kubernetes configuration",
        "Intermediate",
        "https://kubernetes.io/docs/concepts/configuration/",
        "ConfigMaps, Secrets and resource requests and limits.",
    ),
    _entry(
        "kubernetes",
        "Kubernetes security",
        "Advanced",
        "https://kubernetes.io/docs/concepts/security/",
        "Official overview of Kubernetes security concepts and controls.",
    ),
    # Linux
    _entry(
        "linux",
        "GNU Coreutils manual",
        "Beginner",
        "https://www.gnu.org/software/coreutils/manual/coreutils.html",
        "Official manual for ls, cat, chmod, grep and the other core command-line tools.",
    ),
    _entry(
        "linux",
        "Linux man-pages",
        "Intermediate",
        "https://man7.org/linux/man-pages/",
        "Reference pages for Linux commands, system calls and configuration files.",
    ),
    _entry(
        "linux",
        "GNU Bash manual",
        "Intermediate",
        "https://www.gnu.org/software/bash/manual/bash.html",
        "Official manual for Bash syntax, variables, redirection and scripts.",
    ),
    _entry(
        "linux",
        "systemd manual pages",
        "Intermediate",
        "https://www.freedesktop.org/software/systemd/man/latest/",
        "Official documentation for systemd units, services and journal logs.",
    ),
    # Git and GitHub
    _entry(
        "git",
        "Pro Git book",
        "Beginner",
        "https://git-scm.com/book/en/v2",
        "Free official book covering Git basics, branching, merging and remotes.",
    ),
    _entry(
        "git",
        "GitHub: Using Git",
        "Beginner",
        "https://docs.github.com/en/get-started/using-git",
        "GitHub documentation for common Git commands and workflows.",
    ),
    _entry(
        "git",
        "GitHub: About pull requests",
        "Intermediate",
        "https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/about-pull-requests",
        "How pull requests support review, discussion and safe merging.",
    ),
    # Jenkins
    _entry(
        "jenkins",
        "Jenkins Pipeline",
        "Beginner",
        "https://www.jenkins.io/doc/book/pipeline/",
        "Official guide to declarative and scripted Jenkins pipelines.",
    ),
    _entry(
        "jenkins",
        "Jenkins tutorials",
        "Beginner",
        "https://www.jenkins.io/doc/tutorials/",
        "Step-by-step official tutorials for common Jenkins pipelines.",
    ),
    _entry(
        "jenkins",
        "Using credentials in Jenkins",
        "Intermediate",
        "https://www.jenkins.io/doc/book/using/using-credentials/",
        "How Jenkins stores secrets and exposes them safely to pipeline steps.",
    ),
    # CI/CD
    _entry(
        "cicd",
        "GitHub Actions documentation",
        "Beginner",
        "https://docs.github.com/en/actions",
        "Official documentation for workflows, jobs, runners and secrets in GitHub Actions.",
    ),
    _entry(
        "cicd",
        "GitHub Actions security hardening",
        "Advanced",
        "https://docs.github.com/en/actions/security-guides/security-hardening-for-github-actions",
        "Official guidance for limiting permissions, protecting secrets and pinning actions.",
    ),
    _entry(
        "cicd",
        "Continuous integration and delivery with Jenkins",
        "Intermediate",
        "https://www.jenkins.io/doc/book/pipeline/",
        "Pipeline stages, credentials and deployment patterns with Jenkins.",
    ),
    # Terraform
    _entry(
        "terraform",
        "Terraform tutorials",
        "Beginner",
        "https://developer.hashicorp.com/terraform/tutorials",
        "Official hands-on tutorials for the Terraform workflow.",
    ),
    _entry(
        "terraform",
        "Terraform language documentation",
        "Intermediate",
        "https://developer.hashicorp.com/terraform/language",
        "Providers, resources, variables, outputs and modules in the Terraform language.",
    ),
    _entry(
        "terraform",
        "Terraform CLI commands",
        "Intermediate",
        "https://developer.hashicorp.com/terraform/cli/commands",
        "Official reference for init, validate, fmt, plan, apply and destroy.",
    ),
    _entry(
        "terraform",
        "Terraform state",
        "Advanced",
        "https://developer.hashicorp.com/terraform/language/state",
        "How Terraform state maps configuration to real infrastructure and how to protect it.",
    ),
    # Monitoring
    _entry(
        "monitoring",
        "Prometheus overview",
        "Beginner",
        "https://prometheus.io/docs/introduction/overview/",
        "Official introduction to Prometheus metrics, labels and alerting.",
    ),
    _entry(
        "monitoring",
        "Grafana documentation",
        "Beginner",
        "https://grafana.com/docs/grafana/latest/",
        "Official documentation for dashboards, data sources and alerting in Grafana.",
    ),
    _entry(
        "monitoring",
        "OpenTelemetry documentation",
        "Intermediate",
        "https://opentelemetry.io/docs/",
        "Open standard and tools for traces, metrics and logs.",
    ),
    _entry(
        "monitoring",
        "Monitoring distributed systems (Google SRE book)",
        "Advanced",
        "https://sre.google/sre-book/monitoring-distributed-systems/",
        "The golden signals and practical alerting advice from Google SRE.",
    ),
    # Networking
    _entry(
        "networking",
        "What is DNS?",
        "Beginner",
        "https://www.cloudflare.com/learning/dns/what-is-dns/",
        "Cloudflare explains DNS records, resolvers and caching in plain language.",
    ),
    _entry(
        "networking",
        "MDN: An overview of HTTP",
        "Beginner",
        "https://developer.mozilla.org/en-US/docs/Web/HTTP/Overview",
        "HTTP requests, responses, methods and headers explained by MDN.",
    ),
    _entry(
        "networking",
        "RFC 1918: Address allocation for private internets",
        "Intermediate",
        "https://www.rfc-editor.org/rfc/rfc1918",
        "The standard that defines private IPv4 address ranges.",
    ),
    _entry(
        "networking",
        "Kubernetes Services and networking",
        "Intermediate",
        "https://kubernetes.io/docs/concepts/services-networking/",
        "How Kubernetes connects pods, services and cluster networking.",
    ),
    # Security
    _entry(
        "security",
        "OWASP Top Ten",
        "Beginner",
        "https://owasp.org/www-project-top-ten/",
        "The most common web application security risks and how to reduce them.",
    ),
    _entry(
        "security",
        "OWASP Secrets Management Cheat Sheet",
        "Intermediate",
        "https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html",
        "Practical guidance for storing, rotating and redacting secrets.",
    ),
    _entry(
        "security",
        "Kubernetes security concepts",
        "Intermediate",
        "https://kubernetes.io/docs/concepts/security/",
        "Official Kubernetes security documentation and best practices.",
    ),
    _entry(
        "security",
        "CISA: StopRansomware guide",
        "Intermediate",
        "https://www.cisa.gov/stopransomware/ransomware-guide",
        "CISA guidance on backups, incident response and recovery.",
    ),
)
"""Static catalogue used by :mod:`src.recommendations.learning_resources`."""


def catalogue_snapshot() -> tuple[dict[str, Any], ...]:
    """Return the catalogue as JSON-friendly dictionaries."""
    return tuple(
        {
            "topic": entry.topic,
            "name": entry.name,
            "technology": entry.technology,
            "level": entry.level,
            "url": entry.url,
            "description": entry.description,
        }
        for entry in RESOURCE_CATALOGUE
    )


def entries_for_topic(topic: str) -> tuple[ResourceCatalogueEntry, ...]:
    """Return catalogue entries for one canonical topic."""
    return tuple(entry for entry in RESOURCE_CATALOGUE if entry.topic == topic)


def topics_iter() -> Iterable[str]:
    """Return canonical topic names in catalogue order."""
    return tuple(TOPIC_LABELS)


__all__ = [
    "ALLOWED_RESOURCE_DOMAINS",
    "LEARNING_LEVELS",
    "RESOURCE_CATALOGUE",
    "ResourceCatalogueEntry",
    "TOPIC_LABELS",
    "catalogue_snapshot",
    "entries_for_topic",
    "topics_iter",
    "validate_resource_url",
]
