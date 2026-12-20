import json
from pathlib import Path

from chonkie import RecursiveChunker
from docling.document_converter import DocumentConverter

DOCS_DIR = Path("docs")
OUTPUT_DIR = Path("output")
EXTRACTED_PATH = OUTPUT_DIR / "generated.md"
CHUNKS_PATH = OUTPUT_DIR / "generated_chunks.json"

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".doc",
    ".pptx",
    ".ppt",
    ".xlsx",
    ".xls",
    ".html",
    ".htm",
    ".md",
    ".csv",
    ".rtf",
    ".odt",
}

CHUNK_SIZE = 800
MIN_CHARS_PER_CHUNK = 50


def discover_documents(docs_dir: Path) -> list[Path]:
    if not docs_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {docs_dir}")

    return sorted(
        path
        for path in docs_dir.rglob("*")
        if path.is_file()
        and not path.name.startswith((".", "~$"))
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def build_chunker() -> RecursiveChunker:
    return RecursiveChunker.from_recipe(
        "markdown",
        lang="en",
        tokenizer="character",
        chunk_size=CHUNK_SIZE,
        min_characters_per_chunk=MIN_CHARS_PER_CHUNK,
    )


def chunk_markdown(chunker: RecursiveChunker,text: str,source_name: str,start_id: int = 0,) -> list[dict]:
    chunks = []
    for chunk in chunker.chunk(text):
        cleaned_text = chunk.text.strip()
        if not cleaned_text:
            continue
        chunks.append(
            {
                "chunk_id": start_id + len(chunks),
                "text": cleaned_text,
                "token_count": chunk.token_count,
                "metadata": {
                    "source": source_name,
                    "start_index": chunk.start_index,
                    "end_index": chunk.end_index,
                },
            }
        )
    return chunks


def main() -> None:
    documents = discover_documents(DOCS_DIR)
    
    if not documents:
        raise FileNotFoundError(f"No supported documents found in {DOCS_DIR}/")

    print(f"Found {len(documents)} document(s) in {DOCS_DIR}/:")
    for doc_path in documents:
        print(f"  - {doc_path.relative_to(DOCS_DIR).as_posix()}")

    converter = DocumentConverter()
    chunker = build_chunker()

    markdown_sections: list[str] = []
    all_chunks: list[dict] = []

    for doc_path in documents:
        rel_path = doc_path.relative_to(DOCS_DIR)
        source_name = rel_path.with_suffix("").as_posix()

        print(f"Processing {rel_path.as_posix()}...")
        result = converter.convert(str(doc_path))
        markdown = result.document.export_to_markdown()

        markdown_sections.append(f"<!-- source: {rel_path.as_posix()} -->\n\n{markdown}")
        all_chunks.extend(
            chunk_markdown(
                chunker,
                markdown,
                source_name=source_name,
                start_id=len(all_chunks),
            )
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    EXTRACTED_PATH.write_text("\n\n---\n\n".join(markdown_sections), encoding="utf-8")
    print(f"Saved extracted markdown -> {EXTRACTED_PATH}")

    CHUNKS_PATH.write_text(
        json.dumps(all_chunks, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved {len(all_chunks)} chunks -> {CHUNKS_PATH}")


if __name__ == "__main__":
    main()
