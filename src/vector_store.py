"""Stage 2 vector store: one cached ChromaDB connection and index metadata.

The vector database stays in ``index/`` (see :mod:`src.indexing`). This
module adds the Week 2 store layer:

* validated collection names and metadata filters;
* one cached ChromaDB client and collection per folder, so retrieval does not
  reopen the database on every question;
* index metadata written to ``vectorstore/index_metadata.json`` with an atomic
  replace, so a crash cannot leave a half-written JSON file;
* safe error messages that do not hide the cause.

Typical use::

    from src.vector_store import get_collection, read_index_metadata

    collection = get_collection(create=False)
    metadata = read_index_metadata()
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.common import PipelineError, utc_timestamp
from src.config import (
    BASE_DIR,
    DEFAULT_COLLECTION,
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_OUTPUT_FILE,
    INDEX_DIR,
    VECTORSTORE_DIR,
)
from src.security import ensure_within_roots

logger = logging.getLogger(__name__)

INDEX_METADATA_NAME = "index_metadata.json"
"""File name of the Week 2 index metadata record."""

INDEX_METADATA_SCHEMA_VERSION = 1

ALLOWED_FILTER_FIELDS: frozenset[str] = frozenset(
    {
        "category",
        "source",
        "source_path",
        "file_type",
        "title",
        "heading_path",
        "strategy",
        "chunk_id",
    }
)
"""Metadata fields that a caller may use in a filter."""

MAX_FILTER_VALUES = 100
"""Maximum values in one ``$in`` filter."""

_COLLECTION_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,61}[A-Za-z0-9]$")
_FILTER_KEY_RE = re.compile(r"^[A-Za-z0-9_]+$")


class VectorStoreError(PipelineError):
    """Raised when the vector store cannot be opened or used."""


class InvalidCollectionNameError(VectorStoreError):
    """Raised when a ChromaDB collection name is not valid."""


class InvalidFilterError(VectorStoreError):
    """Raised when a metadata filter is not allowed."""


class IndexMetadataError(VectorStoreError):
    """Raised when the index metadata file is unreadable or inconsistent."""


_lock = threading.RLock()
_clients: dict[str, Any] = {}
_collections: dict[tuple[str, str], Any] = {}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_collection_name(collection_name: str) -> str:
    """Return a valid ChromaDB collection name or raise.

    ChromaDB allows 3 to 63 characters: letters, digits, underscore and
    hyphen, and the name must start and end with a letter or digit.
    """
    if not isinstance(collection_name, str) or not collection_name.strip():
        raise InvalidCollectionNameError(
            "The collection name must be text with at least 3 characters."
        )
    name = collection_name.strip()
    if ".." in name or not _COLLECTION_NAME_RE.match(name):
        raise InvalidCollectionNameError(
            f"Invalid collection name {name!r}. Use 3 to 63 letters, digits, "
            "underscores or hyphens, and start and end with a letter or digit."
        )
    return name


def resolve_index_dir(
    index_dir: Path | str = INDEX_DIR,
    *,
    roots: Sequence[Path | str] | None = None,
) -> Path:
    """Resolve the index folder and optionally keep it inside ``roots``.

    Raises:
        PathTraversalError: If ``roots`` is given and the folder is outside.
    """
    if roots is not None:
        return ensure_within_roots(index_dir, roots)
    return Path(index_dir).expanduser().resolve(strict=False)


def validate_filter(where: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Validate and copy a ChromaDB metadata filter.

    Only the fields in :data:`ALLOWED_FILTER_FIELDS` are allowed. A value may
    be a non-empty string, or ``{"$in": [string, ...]}`` with at most
    :data:`MAX_FILTER_VALUES` values, or ``{"$eq": string}``.

    Returns:
        A clean filter dictionary, or ``None`` when there is no filter.

    Raises:
        InvalidFilterError: If a field, operator or value is not allowed.
    """
    if where is None:
        return None
    if not isinstance(where, Mapping):
        raise InvalidFilterError("A metadata filter must be a mapping.")
    if not where:
        return None

    cleaned: dict[str, Any] = {}
    for key, value in where.items():
        if not isinstance(key, str) or not _FILTER_KEY_RE.match(key):
            raise InvalidFilterError(
                "A metadata filter field must be a plain field name."
            )
        if key not in ALLOWED_FILTER_FIELDS:
            raise InvalidFilterError(
                f"Filter field {key!r} is not allowed. Use one of: "
                f"{', '.join(sorted(ALLOWED_FILTER_FIELDS))}."
            )
        cleaned[key] = _validate_filter_value(key, value)
    return cleaned


def _validate_filter_value(field: str, value: Any) -> Any:
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise InvalidFilterError(f"Filter value for {field!r} must not be empty.")
        return text

    if not isinstance(value, Mapping) or len(value) != 1:
        raise InvalidFilterError(
            f"Filter value for {field!r} must be text or a single operator such as $in."
        )
    operator, operand = next(iter(value.items()))
    if operator == "$eq":
        if not isinstance(operand, str) or not operand.strip():
            raise InvalidFilterError(
                f"The $eq value for {field!r} must be non-empty text."
            )
        return {"$eq": operand.strip()}
    if operator == "$in":
        if (
            isinstance(operand, (str, bytes))
            or not isinstance(operand, Sequence)
            or not operand
        ):
            raise InvalidFilterError(
                f"The $in filter for {field!r} must be a non-empty list of text."
            )
        if len(operand) > MAX_FILTER_VALUES:
            raise InvalidFilterError(
                f"The $in filter for {field!r} has {len(operand)} values. "
                f"The limit is {MAX_FILTER_VALUES}."
            )
        values: list[str] = []
        for item in operand:
            if not isinstance(item, str) or not item.strip():
                raise InvalidFilterError(
                    f"Every value in the $in filter for {field!r} must be non-empty text."
                )
            values.append(item.strip())
        return {"$in": values}
    raise InvalidFilterError(
        f"Unsupported filter operator {operator!r} for {field!r}. "
        "Use $eq or $in."
    )


# ---------------------------------------------------------------------------
# Cached ChromaDB connections
# ---------------------------------------------------------------------------


def _import_chromadb():
    try:
        import chromadb  # noqa: F401
    except ImportError as exc:  # pragma: no cover - environment problem
        raise VectorStoreError(
            "ChromaDB is not installed. Run "
            "`python -m pip install -r requirements.txt` and try again."
        ) from exc
    return chromadb


def _create_client(chromadb, directory: Path):
    try:
        settings = chromadb.Settings(anonymized_telemetry=False)
        return chromadb.PersistentClient(path=str(directory), settings=settings)
    except Exception:  # pragma: no cover - older ChromaDB builds
        return chromadb.PersistentClient(path=str(directory))


def get_client(index_dir: Path | str = INDEX_DIR):
    """Return a cached ChromaDB client for ``index_dir``.

    The folder is created when missing. One client is kept per resolved
    folder, so repeated retrieval calls do not reopen the database.
    """
    resolved = resolve_index_dir(index_dir)
    key = str(resolved)
    with _lock:
        client = _clients.get(key)
        if client is not None:
            return client
        chromadb = _import_chromadb()
        resolved.mkdir(parents=True, exist_ok=True)
        client = _create_client(chromadb, resolved)
        _clients[key] = client
        return client


def get_collection(
    index_dir: Path | str = INDEX_DIR,
    collection_name: str = DEFAULT_COLLECTION,
    *,
    create: bool = False,
):
    """Return one cached ChromaDB collection.

    Args:
        index_dir: Folder of the local ChromaDB database (default ``index/``).
        collection_name: Validated collection name.
        create: Create the collection when it is missing.

    Raises:
        InvalidCollectionNameError: If the name is not valid.
        VectorStoreError: If the collection or index folder is missing.
    """
    name = validate_collection_name(collection_name)
    resolved = resolve_index_dir(index_dir)
    key = (str(resolved), name)
    with _lock:
        collection = _collections.get(key)
        if collection is not None:
            return collection

        if not create and not resolved.exists():
            raise VectorStoreError(
                "No index found. Run `python indexing.py` or "
                "`python scripts/build_index.py` first to build the vector "
                f"index in {resolved}."
            )

        client = get_client(resolved)
        try:
            if create:
                collection = client.get_or_create_collection(
                    name=name,
                    metadata={"hnsw:space": "cosine"},
                    embedding_function=None,
                )
            else:
                collection = client.get_collection(
                    name=name,
                    embedding_function=None,
                )
        except Exception as exc:
            if create:
                raise VectorStoreError(
                    f"Could not open or create collection {name!r}."
                ) from exc
            raise VectorStoreError(
                f"Collection {name!r} was not found in {resolved}. "
                "Run `python indexing.py` to build the index."
            ) from exc

        _collections[key] = collection
        return collection


def clear_vector_store_cache() -> None:
    """Drop cached clients and collections. Intended for tests and after a rebuild."""
    with _lock:
        _collections.clear()
        _clients.clear()


# ---------------------------------------------------------------------------
# Index metadata (vectorstore/index_metadata.json)
# ---------------------------------------------------------------------------


def metadata_path(vectorstore_dir: Path | str = VECTORSTORE_DIR) -> Path:
    """Return the path of the index metadata file."""
    return Path(vectorstore_dir) / INDEX_METADATA_NAME


def validate_index_metadata(metadata: Any) -> dict[str, Any]:
    """Check the shared fields of an index metadata record.

    Raises:
        IndexMetadataError: If a field is missing or has the wrong type.
    """
    if not isinstance(metadata, Mapping):
        raise IndexMetadataError("Index metadata must be a JSON object.")

    required_text = ("collection", "embedding_model", "index_dir")
    for field in required_text:
        value = metadata.get(field)
        if not isinstance(value, str) or not value.strip():
            raise IndexMetadataError(
                f"Index metadata field {field!r} must be non-empty text."
            )
    try:
        validate_collection_name(str(metadata["collection"]))
    except InvalidCollectionNameError as exc:
        raise IndexMetadataError(str(exc)) from exc

    for field in (
        "embedding_dimension",
        "stored_chunks",
        "chunks_count",
        "schema_version",
    ):
        value = metadata.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise IndexMetadataError(
                f"Index metadata field {field!r} must be a whole number of 0 or greater."
            )
    if metadata["embedding_dimension"] < 1:
        raise IndexMetadataError(
            "Index metadata field 'embedding_dimension' must be positive."
        )
    return dict(metadata)


def write_index_metadata(
    metadata: Mapping[str, Any],
    vectorstore_dir: Path | str = VECTORSTORE_DIR,
) -> Path:
    """Write index metadata atomically to ``vectorstore/index_metadata.json``.

    The JSON is first written to a temporary file in the same folder, flushed
    to disk and then moved into place. A crash cannot leave a broken file.

    Raises:
        IndexMetadataError: If the record is not valid JSON data.
        OSError: If the destination cannot be written.
    """
    record = dict(metadata)
    record.setdefault("schema_version", INDEX_METADATA_SCHEMA_VERSION)
    record.setdefault("updated_at", utc_timestamp())

    try:
        encoded = json.dumps(record, indent=2, ensure_ascii=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise IndexMetadataError(
            f"Index metadata cannot be written as JSON: {exc}"
        ) from exc

    directory = Path(vectorstore_dir)
    directory.mkdir(parents=True, exist_ok=True)
    destination = metadata_path(directory)
    handle_fd, temp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=str(directory),
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(handle_fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, destination)
    finally:
        temp_path.unlink(missing_ok=True)

    logger.debug("Wrote index metadata (path=%s)", destination)
    return destination


def read_index_metadata(
    vectorstore_dir: Path | str = VECTORSTORE_DIR,
) -> dict[str, Any] | None:
    """Read and validate the index metadata record.

    Returns:
        The metadata dictionary, or ``None`` when the file does not exist.

    Raises:
        IndexMetadataError: If the file exists but is unreadable, not JSON,
            or missing required fields.
    """
    path = metadata_path(vectorstore_dir)
    if not path.exists():
        return None
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise IndexMetadataError(
            f"Could not read the index metadata file {path}."
        ) from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise IndexMetadataError(
            f"The index metadata file {path} is not valid JSON. "
            "Run `python scripts/build_index.py` to write it again."
        ) from exc
    return validate_index_metadata(data)


def build_index_metadata(
    *,
    index_dir: Path | str = INDEX_DIR,
    collection_name: str = DEFAULT_COLLECTION,
    embedding_model: str,
    embedding_dimension: int = DEFAULT_EMBEDDING_DIMENSION,
    chunks_file: Path | str = DEFAULT_OUTPUT_FILE,
    chunks_sha256: str = "",
    chunks_count: int = 0,
    stored_chunks: int | None = None,
    vectorstore_dir: Path | str = VECTORSTORE_DIR,
) -> dict[str, Any]:
    """Build, validate and write the Week 2 index metadata record.

    Args:
        index_dir: ChromaDB folder.
        collection_name: Collection that holds the chunks.
        embedding_model: Model used to embed the chunks.
        embedding_dimension: Vector length of that model.
        chunks_file: Week 1 chunks file that the index was built from.
        chunks_sha256: Fingerprint of the chunks file.
        chunks_count: Number of valid chunks in the file.
        stored_chunks: Number of vectors in the collection. ``None`` reads the
            current collection count without creating the collection.
        vectorstore_dir: Folder for ``index_metadata.json``.

    Returns:
        The metadata dictionary that was written.

    Raises:
        InvalidCollectionNameError: If the collection name is not valid.
        IndexMetadataError: If an argument is invalid.
        VectorStoreError: If the collection cannot be counted.
    """
    name = validate_collection_name(collection_name)
    if not isinstance(embedding_model, str) or not embedding_model.strip():
        raise IndexMetadataError("embedding_model must be non-empty text.")
    if (
        isinstance(embedding_dimension, bool)
        or not isinstance(embedding_dimension, int)
        or embedding_dimension < 1
    ):
        raise IndexMetadataError("embedding_dimension must be a positive whole number.")
    if isinstance(chunks_count, bool) or not isinstance(chunks_count, int) or chunks_count < 0:
        raise IndexMetadataError("chunks_count must be a whole number of 0 or greater.")

    if stored_chunks is None:
        try:
            collection = get_collection(index_dir, name, create=False)
        except VectorStoreError:
            stored_chunks = 0
        else:
            stored_chunks = int(collection.count())
    if (
        isinstance(stored_chunks, bool)
        or not isinstance(stored_chunks, int)
        or stored_chunks < 0
    ):
        raise IndexMetadataError("stored_chunks must be a whole number of 0 or greater.")

    record = {
        "schema_version": INDEX_METADATA_SCHEMA_VERSION,
        "collection": name,
        "index_dir": str(Path(index_dir)),
        "embedding_model": embedding_model.strip(),
        "embedding_dimension": embedding_dimension,
        "chunks_file": str(chunks_file),
        "chunks_sha256": str(chunks_sha256),
        "chunks_count": chunks_count,
        "stored_chunks": stored_chunks,
        "updated_at": utc_timestamp(),
    }
    validate_index_metadata(record)
    write_index_metadata(record, vectorstore_dir)
    return record


def check_metadata_matches(
    metadata: Mapping[str, Any],
    *,
    embedding_model: str | None = None,
    embedding_dimension: int | None = None,
    collection_name: str | None = None,
) -> None:
    """Raise when a metadata record does not match the expected embedding.

    Raises:
        IndexMetadataError: If a model, dimension or collection differs.
    """
    if embedding_model is not None and metadata.get("embedding_model") != embedding_model:
        raise IndexMetadataError(
            "The index was built with embedding model "
            f"{metadata.get('embedding_model')!r}, but the current model is "
            f"{embedding_model!r}. Use the same model or rebuild the index."
        )
    if (
        embedding_dimension is not None
        and metadata.get("embedding_dimension") != embedding_dimension
    ):
        raise IndexMetadataError(
            "The index was built with embedding dimension "
            f"{metadata.get('embedding_dimension')}, but the current model "
            f"uses {embedding_dimension}. Rebuild the index or use the same model."
        )
    if collection_name is not None:
        expected = validate_collection_name(collection_name)
        if metadata.get("collection") != expected:
            raise IndexMetadataError(
                f"The metadata describes collection {metadata.get('collection')!r}, "
                f"not {expected!r}."
            )


__all__ = [
    "ALLOWED_FILTER_FIELDS",
    "INDEX_METADATA_NAME",
    "INDEX_METADATA_SCHEMA_VERSION",
    "IndexMetadataError",
    "InvalidCollectionNameError",
    "InvalidFilterError",
    "MAX_FILTER_VALUES",
    "VectorStoreError",
    "build_index_metadata",
    "check_metadata_matches",
    "clear_vector_store_cache",
    "get_client",
    "get_collection",
    "metadata_path",
    "read_index_metadata",
    "resolve_index_dir",
    "validate_collection_name",
    "validate_filter",
    "validate_index_metadata",
    "write_index_metadata",
]
