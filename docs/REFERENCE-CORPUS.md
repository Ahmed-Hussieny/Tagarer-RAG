# Shared knowledge and private uploads

The service uses retrieval-augmented generation (RAG): it parses PDF/TXT/DOCX files, chunks their text, embeds the chunks, and retrieves relevant passages for each question. This uses the indexed documents as a searchable knowledge base; it does not fine-tune model weights. OCR-ready PDFs need a searchable text layer. TXT files support UTF-8 and Windows-1256 Arabic.

## Visibility

- Documents uploaded by a signed-in user are private to that user.
- Reference documents imported through the admin-only `/api/v1/upload/shared` route are available to all users.
- Chat, Q&A and search retrieve only shared reference documents plus the authenticated user's own uploads. Semantic Q&A cache entries are scoped by user.

## Import the shared corpus

Run from the `code/` directory so the service settings load from `.env`:

```bash
python backend/scripts/import_reference_corpus.py /path/to/ocr-corpus \
  --base-url https://ai.tagarer.com/api/v1 \
  --manifest /path/to/ocr-corpus/.tagarer-import-manifest.json
```

The command scans recursively for PDF, TXT and DOCX files and uploads them sequentially. It uses the production AI service JWT secret from the service's settings, so that secret must match the deployed AI service. The manifest makes reruns skip files that were already accepted. Each document is indexed asynchronously; the service's document status should reach `indexed` before users ask questions about it. Existing documents are private after the visibility migration; re-import the reference corpus through this script to mark it shared.

User uploads go through the Node API's authenticated `/api/v1/ai/upload` route. They do not receive shared visibility.
