import hashlib
import json
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

OUTPUT_DIR = Path("output")
INPUT_PATH = OUTPUT_DIR / "generated_embeddings.json"


def generate_doc_id(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def generate_point_id(source: str, text: str) -> str:
    digest = hashlib.sha256(f"{source}\0{text}".encode("utf-8")).digest()
    return str(uuid.UUID(bytes=digest[:16]))


def main() -> None:
    load_dotenv()

    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Embeddings file not found: {INPUT_PATH}")

    qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
    collection_name = os.getenv("COLLECTION_NAME", "college_rag")

    embedded_chunks = json.loads(INPUT_PATH.read_text(encoding="utf-8"))
    if not embedded_chunks:
        raise ValueError(f"No embedded chunks found in {INPUT_PATH}")

    vector_size = len(embedded_chunks[0]["embedding"])
    client = QdrantClient(url=qdrant_url)

    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
            ),
        )
        print(f"Created collection '{collection_name}' (dim={vector_size})")
    else:
        print(f"Collection '{collection_name}' already exists.")

    points: list[PointStruct] = []
    seen_ids: set[str] = set()
    skipped_duplicates = 0

    for chunk in embedded_chunks:
        metadata = chunk.get("metadata", {})
        source = metadata.get("source", "unknown")
        point_id = generate_point_id(source, chunk["text"])

        if point_id in seen_ids:
            skipped_duplicates += 1
            continue
        seen_ids.add(point_id)

        points.append(
            PointStruct(
                id=point_id,
                vector=chunk["embedding"],
                payload={
                    "text": chunk["text"],
                    **metadata,
                    "doc_id": generate_doc_id(source),
                },
            )
        )

    client.upsert(collection_name=collection_name, points=points)
    info = client.get_collection(collection_name)

    print(f"Chunks processed: {len(embedded_chunks)}")
    if skipped_duplicates:
        print(f"Duplicate chunks skipped in batch: {skipped_duplicates}")
    print(f"Points upserted: {len(points)}")
    print(f"Total points in '{collection_name}': {info.points_count}")


if __name__ == "__main__":
    main()
