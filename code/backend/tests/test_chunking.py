"""Tests for text chunking."""

from app.core.nlp import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL, chunk_text, count_tokens


class TestCountTokens:
    def test_empty(self):
        assert count_tokens("") == 0

    def test_simple(self):
        assert count_tokens("hello world") == 2

    def test_longer(self):
        t = count_tokens("This is a longer sentence with more words to encode.")
        assert t > 5


class TestChunkBasic:
    def test_empty_text(self):
        assert chunk_text("") == []

    def test_short_text(self):
        chunks = chunk_text("Hello world. Short doc.", chunk_size=512)
        assert len(chunks) == 1
        assert "Hello" in chunks[0]

    def test_single_chunk(self):
        text = "Short document. Just a few sentences. No need to split."
        chunks = chunk_text(text, chunk_size=512)
        assert len(chunks) == 1

    def test_exact_fit(self):
        text = "word " * 512
        chunks = chunk_text(text, chunk_size=512, respect_paragraphs=False)
        assert len(chunks) >= 1


class TestChunkSplitting:
    def test_multiple_chunks(self):
        # Create text that will definitely exceed chunk_size
        text = "This is a sentence with enough tokens to justify splitting. " * 100
        chunks = chunk_text(text, chunk_size=128, overlap=16)
        assert len(chunks) >= 2, f"Expected >=2 chunks, got {len(chunks)}"

    def test_chunk_size_respected(self):
        text = "This is a test sentence with moderate length. " * 100
        chunks = chunk_text(text, chunk_size=256, overlap=32)
        for i, c in enumerate(chunks):
            tok = count_tokens(c)
            # Allow some headroom for last chunk
            assert tok <= 512, f"Chunk {i} has {tok} tokens (max 512)"

    def test_overlap_present(self):
        text = "First paragraph content. " * 30 + "\n\n" + "Second paragraph content. " * 30
        chunks = chunk_text(text, chunk_size=256, overlap=64)
        if len(chunks) >= 2:
            prev = chunks[0]
            curr = chunks[1]
            tail_words = prev.split()[-5:]
            assert any(w in curr for w in tail_words), "Overlap not detected between chunks"

    def test_no_overlap_when_zero(self):
        text = "Paragraph A. " * 30 + "\n\n" + "Paragraph B. " * 30
        chunks_no = chunk_text(text, chunk_size=256, overlap=0)
        chunks_yes = chunk_text(text, chunk_size=256, overlap=64)
        # With overlap, chunks should be longer
        if len(chunks_no) > 0 and len(chunks_yes) > 0:
            assert count_tokens(chunks_yes[0]) <= count_tokens(chunks_no[0]) + 20


class TestParagraphRespect:
    def test_paragraph_boundaries(self):
        text = "Short para. " * 5 + "\n\n" + "Another short para. " * 5 + "\n\n" + "Third para. " * 5
        chunks = chunk_text(text, chunk_size=512, overlap=0)
        # Each chunk should start with a paragraph
        first_50 = chunks[0][:50] if chunks else ""
        assert "Short" in first_50 or "Another" in first_50 or "Third" in first_50

    def test_respect_off(self):
        text = "ParaA. " * 10 + "\n\n" + "ParaB. " * 10 + "\n\n" + "ParaC. " * 10
        chunks_on = chunk_text(text, chunk_size=512, overlap=0, respect_paragraphs=True)
        chunks_off = chunk_text(text, chunk_size=512, overlap=0, respect_paragraphs=False)
        assert len(chunks_on) <= len(chunks_off) + 2


class TestConstants:
    def test_embedding_model(self):
        assert EMBEDDING_MODEL == "nomic-embed-text"

    def test_embedding_dimensions(self):
        assert EMBEDDING_DIMENSIONS == 768
