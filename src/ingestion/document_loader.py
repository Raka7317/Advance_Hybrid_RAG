
import re
import html
from pathlib import Path

from langchain_core.documents import Document


# Folder containing original VTT files
RAW_DATA_PATH = Path("data/raw")


def clean_vtt_content(content):
    """
    Remove VTT timestamps and formatting.
    Keep only the actual transcript text.
    """

    # Split file into subtitle blocks
    blocks = re.split(r"\n\s*\n", content)

    transcript = []

    for block in blocks:

        lines = block.strip().splitlines()

        if not lines:
            continue

        # Ignore VTT header and metadata blocks
        first_line = lines[0].strip().upper()

        if (
            first_line.startswith("WEBVTT")
            or first_line.startswith("NOTE")
            or first_line.startswith("STYLE")
            or first_line.startswith("REGION")
        ):
            continue

        # Find the subtitle timestamp line
        timestamp_index = None

        for i, line in enumerate(lines):
            if "-->" in line:
                timestamp_index = i
                break

        # Ignore blocks without timestamps
        if timestamp_index is None:
            continue

        # Keep only lines after the timestamp
        text_lines = lines[timestamp_index + 1:]

        text = " ".join(text_lines)

        # Remove HTML and subtitle formatting tags
        text = re.sub(r"<[^>]+>", "", text)

        # Decode HTML entities
        text = html.unescape(text)

        # Remove unnecessary spaces
        text = re.sub(r"\s+", " ", text).strip()

        if text:
            transcript.append(text)

    return "\n".join(transcript)


def load_vtt_documents():

    documents = []

    # Check whether raw folder exists
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Folder not found: {RAW_DATA_PATH}"
        )

    # Find all VTT files
    vtt_files = list(RAW_DATA_PATH.glob("*.vtt"))

    if not vtt_files:
        raise FileNotFoundError(
            "No VTT files found in data/raw/"
        )

    print(f"Found {len(vtt_files)} VTT files")

    # Read each VTT file
    for file_path in vtt_files:

        print(f"Loading: {file_path.name}")

        with open(file_path, "r", encoding="utf-8-sig") as file:
            content = file.read()

        # Clean transcript
        cleaned_text = clean_vtt_content(content)

        if not cleaned_text.strip():
            print(f"Warning: No transcript text in {file_path.name}")
            continue

        # Create LangChain Document
        document = Document(
            page_content=cleaned_text,
            metadata={
                "source": file_path.name,
                "file_type": "vtt"
            }
        )

        documents.append(document)

    print("\nDocument loading completed!")
    print(f"Total documents loaded: {len(documents)}")

    return documents
