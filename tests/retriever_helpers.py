"""Shared offline helpers for Week 2 retriever tests (no Gemini calls)."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.indexing import ChunkIndexer
from src.vector_store import build_index_metadata
from tests.stage2_fakes import HashEmbeddings, chunk_record, write_chunks

COLLECTION = "week2_retrieval_test"


def add_titles(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return copies of records with a document title."""
    titles = {
        "docker.md": "Docker Basics",
        "kubernetes.md": "Kubernetes Basics",
        "aws_services.md": "Core AWS Services",
        "linux_commands.md": "Linux Basics",
    }
    output: list[dict[str, Any]] = []
    for record in records:
        item = deepcopy(dict(record))
        metadata = dict(item.get("metadata") or {})
        title = titles.get(str(item.get("source")), "Cloud Notes")
        item["title"] = title
        metadata["title"] = title
        item["metadata"] = metadata
        output.append(item)
    return output


def build_temp_index(
    tmp_path: Path,
    records: Iterable[Mapping[str, Any]] | None = None,
    *,
    dim: int = 64,
    collection_name: str = COLLECTION,
    write_metadata: bool = False,
) -> tuple[Path, Path, HashEmbeddings]:
    """Build a real local ChromaDB index with deterministic fake embeddings."""
    record_list = list(records) if records is not None else None
    from tests.stage2_fakes import SAMPLE_CHUNKS

    chunks_path = write_chunks(
        tmp_path / f"{collection_name}.jsonl",
        record_list if record_list is not None else SAMPLE_CHUNKS,
    )
    embeddings = HashEmbeddings(dim=dim)
    ChunkIndexer(
        embeddings=embeddings,
        chunks_path=chunks_path,
        index_dir=tmp_path / "index",
        collection_name=collection_name,
        vectorstore_dir=(tmp_path / "vectorstore") if write_metadata else None,
    ).build()
    return tmp_path / "index", chunks_path, embeddings


def write_custom_index_metadata(
    tmp_path: Path,
    index_dir: Path,
    *,
    collection_name: str = COLLECTION,
    embedding_model: str = "models/gemini-embedding-001",
    embedding_dimension: int = 64,
) -> Path:
    """Write index metadata with chosen model/dimension for mismatch tests."""
    store_dir = tmp_path / "vectorstore"
    build_index_metadata(
        index_dir=index_dir,
        collection_name=collection_name,
        embedding_model=embedding_model,
        embedding_dimension=embedding_dimension,
        chunks_file=tmp_path / "chunks.jsonl",
        chunks_sha256="test-sha",
        chunks_count=4,
        vectorstore_dir=store_dir,
    )
    return store_dir


def topic_records() -> list[dict[str, Any]]:
    """A small corpus covering Docker, AWS, Kubernetes, Linux and Terraform."""
    return [
        chunk_record(
            "docker::0000",
            "Docker containers run Docker images. Use docker run to start a "
            "container. A Dockerfile builds a Docker image.",
            source="docker.md",
            category="devops",
            heading="Docker Basics > Containers",
        ),
        chunk_record(
            "aws_ec2::0000",
            "Amazon AWS EC2 gives virtual servers called instances. An AWS EC2 "
            "security group controls network traffic to the instance.",
            source="aws_services.md",
            category="cloud",
            heading="Core AWS Services > Amazon EC2",
        ),
        chunk_record(
            "kubernetes::0000",
            "Kubernetes Pods are the smallest unit. A Kubernetes Pod runs one "
            "or more containers. Use kubectl to list Kubernetes Pods.",
            source="kubernetes.md",
            category="devops",
            heading="Kubernetes Basics > Pods",
        ),
        chunk_record(
            "linux::0000",
            "Linux commands help you work in a shell. Common Linux commands "
            "are ls, cd, cat, grep and chmod.",
            source="linux_commands.md",
            category="devops",
            heading="Linux Basics > Commands",
        ),
        chunk_record(
            "terraform::0000",
            "Terraform infrastructure as code lets you define cloud resources. "
            "Run terraform plan and terraform apply for Terraform infrastructure.",
            source="terraform.md",
            category="devops",
            heading="Terraform Basics > Workflow",
        ),
    ]
