"""Vertex AI Vector Search helpers."""

from __future__ import annotations

import time
from typing import Any

from .config import (
    GOOGLE_EMBEDDING_DIM,
    VERTEX_APPROXIMATE_NEIGHBORS_COUNT,
    VERTEX_DEPLOYED_INDEX_ID,
    VERTEX_INDEX_ENDPOINT_NAME,
    VERTEX_INDEX_NAME,
    VERTEX_LEAF_NODE_EMBEDDING_COUNT,
    VERTEX_LEAVES_TO_SEARCH_PERCENT,
    VERTEX_LOCATION,
    VERTEX_PROJECT_ID,
    VERTEX_PUBLIC_ENDPOINT_ENABLED,
)

_UPSERT_BATCH_SIZE = 128
_UPSERT_PAUSE_SECONDS = 10
_UPSERT_RETRY_SECONDS = 30
_UPSERT_MAX_RETRIES = 8


def ensure_vertex_config() -> None:
    missing = []
    if not VERTEX_PROJECT_ID:
        missing.append("VERTEX_PROJECT_ID")
    if not VERTEX_LOCATION:
        missing.append("VERTEX_LOCATION")
    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(f"Missing Vertex configuration: {joined}")


def create_streaming_index(display_name: str):
    ensure_vertex_config()
    aiplatform = _aiplatform()
    aiplatform.init(project=VERTEX_PROJECT_ID, location=VERTEX_LOCATION)
    return aiplatform.MatchingEngineIndex.create_tree_ah_index(
        display_name=display_name,
        dimensions=GOOGLE_EMBEDDING_DIM,
        approximate_neighbors_count=VERTEX_APPROXIMATE_NEIGHBORS_COUNT,
        leaf_node_embedding_count=VERTEX_LEAF_NODE_EMBEDDING_COUNT,
        distance_measure_type="DOT_PRODUCT_DISTANCE",
        feature_norm_type="UNIT_L2_NORM",
        index_update_method="STREAM_UPDATE",
    )


def create_index_endpoint(display_name: str):
    ensure_vertex_config()
    aiplatform = _aiplatform()
    aiplatform.init(project=VERTEX_PROJECT_ID, location=VERTEX_LOCATION)
    if VERTEX_PUBLIC_ENDPOINT_ENABLED:
        return aiplatform.MatchingEngineIndexEndpoint.create(
            display_name=display_name,
            public_endpoint_enabled=True,
        )
    raise RuntimeError(
        "Private Vertex index endpoints are not wired yet. "
        "Set VERTEX_PUBLIC_ENDPOINT_ENABLED=1 for the first pass."
    )


def deploy_index(index_name: str | None = None, endpoint_name: str | None = None) -> Any:
    ensure_vertex_config()
    target_index = index_name or VERTEX_INDEX_NAME
    target_endpoint = endpoint_name or VERTEX_INDEX_ENDPOINT_NAME
    if not target_index or not target_endpoint:
        raise RuntimeError(
            "VERTEX_INDEX_NAME and VERTEX_INDEX_ENDPOINT_NAME are required to deploy."
        )

    aiplatform = _aiplatform()
    aiplatform.init(project=VERTEX_PROJECT_ID, location=VERTEX_LOCATION)
    index = aiplatform.MatchingEngineIndex(index_name=target_index)
    endpoint = aiplatform.MatchingEngineIndexEndpoint(index_endpoint_name=target_endpoint)
    return endpoint.deploy_index(
        index=index,
        deployed_index_id=VERTEX_DEPLOYED_INDEX_ID,
    )


def upsert_datapoints(datapoints: list[dict]) -> None:
    ensure_vertex_config()
    if not VERTEX_INDEX_NAME:
        raise RuntimeError("VERTEX_INDEX_NAME is required for Vertex upserts.")
    if not datapoints:
        return

    aiplatform = _aiplatform()
    aiplatform_v1 = _aiplatform_v1()
    aiplatform.init(project=VERTEX_PROJECT_ID, location=VERTEX_LOCATION)
    index = aiplatform.MatchingEngineIndex(index_name=VERTEX_INDEX_NAME)

    for start in range(0, len(datapoints), _UPSERT_BATCH_SIZE):
        batch = datapoints[start : start + _UPSERT_BATCH_SIZE]
        sdk_datapoints = [
            aiplatform_v1.IndexDatapoint(
                datapoint_id=item["id"],
                feature_vector=item["embedding"],
            )
            for item in batch
        ]
        _upsert_batch_with_retry(index, sdk_datapoints, start, len(datapoints))
        done = min(start + _UPSERT_BATCH_SIZE, len(datapoints))
        print(f"  Upserted {done}/{len(datapoints)} datapoints to Vertex")
        if done < len(datapoints):
            time.sleep(_UPSERT_PAUSE_SECONDS)


def remove_datapoints(datapoint_ids: list[str]) -> None:
    ensure_vertex_config()
    if not datapoint_ids:
        return
    if not VERTEX_INDEX_NAME:
        raise RuntimeError("VERTEX_INDEX_NAME is required for Vertex deletes.")

    aiplatform = _aiplatform()
    aiplatform.init(project=VERTEX_PROJECT_ID, location=VERTEX_LOCATION)
    index = aiplatform.MatchingEngineIndex(index_name=VERTEX_INDEX_NAME)
    index.remove_datapoints(datapoint_ids=datapoint_ids)


def find_neighbors(query_embedding: list[float], top_k: int) -> list[dict]:
    ensure_vertex_config()
    if not VERTEX_INDEX_ENDPOINT_NAME:
        raise RuntimeError(
            "VERTEX_INDEX_ENDPOINT_NAME is required for Vertex queries."
        )

    aiplatform = _aiplatform()
    aiplatform.init(project=VERTEX_PROJECT_ID, location=VERTEX_LOCATION)
    endpoint = aiplatform.MatchingEngineIndexEndpoint(
        index_endpoint_name=VERTEX_INDEX_ENDPOINT_NAME,
    )
    neighbors = endpoint.find_neighbors(
        deployed_index_id=VERTEX_DEPLOYED_INDEX_ID,
        queries=[query_embedding],
        num_neighbors=top_k,
        approx_num_neighbors=max(top_k, VERTEX_APPROXIMATE_NEIGHBORS_COUNT),
        fraction_leaf_nodes_to_search_override=VERTEX_LEAVES_TO_SEARCH_PERCENT / 100.0,
    )
    if not neighbors:
        return []

    items = []
    for match in neighbors[0]:
        items.append({
            "id": match.id,
            "distance": float(match.distance),
        })
    return items


def _aiplatform():
    from google.cloud import aiplatform

    return aiplatform


def _aiplatform_v1():
    from google.cloud import aiplatform_v1

    return aiplatform_v1


def _upsert_batch_with_retry(index, sdk_datapoints: list, start: int, total: int) -> None:
    try:
        from google.api_core import exceptions as google_exceptions
    except Exception:
        google_exceptions = None

    for attempt in range(1, _UPSERT_MAX_RETRIES + 1):
        try:
            index.upsert_datapoints(datapoints=sdk_datapoints)
            return
        except Exception as exc:
            if google_exceptions is None:
                raise

            retriable = isinstance(
                exc,
                (
                    google_exceptions.ResourceExhausted,
                    google_exceptions.ServiceUnavailable,
                    google_exceptions.InternalServerError,
                    google_exceptions.TooManyRequests,
                ),
            )
            if not retriable or attempt >= _UPSERT_MAX_RETRIES:
                raise

            first = start + 1
            last = min(start + len(sdk_datapoints), total)
            print(
                f"  Vertex throttled batch {first}-{last}/{total}; "
                f"retrying in {_UPSERT_RETRY_SECONDS}s (attempt {attempt}/{_UPSERT_MAX_RETRIES})"
            )
            time.sleep(_UPSERT_RETRY_SECONDS)
