import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

OUTPUT_DIR = Path("output")
INPUT_PATH = OUTPUT_DIR / "generated_chunks.json"
OUTPUT_PATH = OUTPUT_DIR / "generated_embeddings.json"
NOMIC_DOCUMENT_PREFIX = "search_document: "


def load_env_config() -> tuple[str, str, str]:
    load_dotenv()
    base_url = os.getenv("BASE_URL")
    api_key = os.getenv("API_KEY")
    embed_model = os.getenv("EMBEDDING_MODEL")

    missing = [
        name
        for name, value in (
            ("BASE_URL", base_url),
            ("API_KEY", api_key),
            ("EMBEDDING_MODEL", embed_model),
        )
        if not value
    ]
    if missing:
        raise ValueError(f"Missing required environment variables: {', '.join(missing)}")

    return base_url, api_key, embed_model


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Chunks file not found: {INPUT_PATH}")

    base_url, api_key, embed_model = load_env_config()
    client = OpenAI(base_url=base_url, api_key=api_key)

    chunks = json.loads(INPUT_PATH.read_text(encoding="utf-8"))
    if not chunks:
        raise ValueError(f"No chunks found in {INPUT_PATH}")

    texts_to_embed = [f"{NOMIC_DOCUMENT_PREFIX}{chunk['text']}" for chunk in chunks]
    print(f"Generating embeddings for {len(chunks)} chunks using {embed_model}...")

    response = client.embeddings.create(model=embed_model, input=texts_to_embed)
    embedded_chunks = [
        {**chunk, "embedding": item.embedding}
        for chunk, item in zip(chunks, response.data)
    ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(embedded_chunks, ensure_ascii=False),
        encoding="utf-8",
    )

    vector_dim = len(response.data[0].embedding) if response.data else 0
    print(f"Saved {len(embedded_chunks)} embedded chunks (dim={vector_dim}) -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
