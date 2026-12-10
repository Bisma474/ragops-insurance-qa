
from services.ingestion.main import (
    _clean_text,
    _extract_section_metadata,
)


def test_clean_text_removes_extra_spaces():
    text = "  Insurance    Policy   "
    result = _clean_text(text)

    assert result == "Insurance Policy"


def test_clean_text_removes_extra_blank_lines():
    text = "First paragraph\n\n\n\nSecond paragraph"
    result = _clean_text(text)

    assert result == "First paragraph\n\nSecond paragraph"


def test_clean_text_removes_leading_and_trailing_spaces():
    text = "   Policy document   "
    result = _clean_text(text)

    assert result == "Policy document"


def test_extract_section_metadata():
    text = "SECTION 2 - COVERAGE\nThis section explains coverage."

    result = _extract_section_metadata(text)

    assert result["section_title"] == "SECTION 2 - COVERAGE"
    assert result["clause_number"] == "2"


def test_extract_clause_metadata():
    text = "4.2 Eligibility Requirements\nThe applicant must qualify."

    result = _extract_section_metadata(text)

    assert result["section_title"] == "Eligibility Requirements"
    assert result["clause_number"] == "4.2"


def test_extract_metadata_without_heading():
    text = "This is ordinary policy text without a heading."

    result = _extract_section_metadata(text)

    assert result["section_title"] is None
    assert result["clause_number"] is None


import services.ingestion.main as ingestion
from types import SimpleNamespace


def test_extract_page_text_from_normal_pdf():
    page = SimpleNamespace(
        get_text=lambda mode: "  Readable PDF text  "
    )

    result = ingestion._extract_page_text(page)

    assert result == "Readable PDF text"


def test_extract_page_text_when_tesseract_missing(monkeypatch):
    monkeypatch.setattr(
        ingestion.shutil,
        "which",
        lambda name: None
    )

    page = SimpleNamespace(
        get_text=lambda mode: ""
    )

    result = ingestion._extract_page_text(page)

    assert result == ""


def test_extract_page_text_uses_ocr(monkeypatch):
    import pytesseract
    from PIL import Image

    monkeypatch.setattr(
        ingestion.shutil,
        "which",
        lambda name: "tesseract"
    )

    monkeypatch.setattr(
        Image,
        "frombytes",
        lambda *args: "fake-image"
    )

    monkeypatch.setattr(
        pytesseract,
        "image_to_string",
        lambda image: "Recognized OCR text"
    )

    page = SimpleNamespace(
        get_text=lambda mode: "",
        get_pixmap=lambda dpi: SimpleNamespace(
            width=1,
            height=1,
            samples=b"\x00\x00\x00"
        )
    )

    result = ingestion._extract_page_text(page)

    assert result == "Recognized OCR text"


def test_chunk_tokens_splits_text(monkeypatch):
    class FakeTokenizer:
        def __call__(self, text, **kwargs):
            return {
                "offset_mapping": [
                    (0, 5),
                    (6, 10),
                    (11, 16),
                    (17, 22),
                ]
            }

    monkeypatch.setattr(
        ingestion,
        "_get_tokenizer",
        lambda: FakeTokenizer()
    )

    result = ingestion._chunk_tokens(
        "Alpha beta gamma delta",
        chunk_size=2,
        overlap_pct=0,
        max_seq_len=10
    )

    assert result == ["Alpha beta", "gamma delta"]


def test_chunk_tokens_applies_overlap(monkeypatch):
    class FakeTokenizer:
        def __call__(self, text, **kwargs):
            return {
                "offset_mapping": [
                    (0, 5),
                    (6, 10),
                    (11, 16),
                    (17, 22),
                ]
            }

    monkeypatch.setattr(
        ingestion,
        "_get_tokenizer",
        lambda: FakeTokenizer()
    )

    result = ingestion._chunk_tokens(
        "Alpha beta gamma delta",
        chunk_size=2,
        overlap_pct=50,
        max_seq_len=10
    )

    assert result == [
        "Alpha beta",
        "beta gamma",
        "gamma delta"
    ]


def test_chunk_tokens_returns_empty_for_blank_text():
    result = ingestion._chunk_tokens("   ")

    assert result == []


import asyncio


def test_ingest_pdf_skips_duplicate(monkeypatch):
    class FakeUploadFile:
        filename = "policy.pdf"

        async def read(self):
            return b"same policy PDF content"

    # Prevent connection to a real Qdrant collection.
    monkeypatch.setattr(
        ingestion,
        "ensure_collection",
        lambda: None
    )

    # Simulate Qdrant finding an existing document.
    monkeypatch.setattr(
        ingestion.qdrant,
        "scroll",
        lambda **kwargs: ([object()], None)
    )

    result = asyncio.run(
        ingestion.ingest_pdf(
            file=FakeUploadFile(),
            document_id="test-policy",
            document_title="Test Policy",
            document_type="policy_wording",
            product_type="general",
            source_url=""
        )
    )

    assert result["status"] == "skipped_duplicate"
    assert result["document_id"] == "test-policy"
    assert result["sha256"] == ingestion.hashlib.sha256(
        b"same policy PDF content"
    ).hexdigest()
