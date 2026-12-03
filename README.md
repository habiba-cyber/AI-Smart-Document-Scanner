# 📄 AI Smart Document Scanner & Semantic Q&A System

An intelligent document scanner, OCR engine, and vector search platform powered by **PyTesseract**, **pdfplumber / pypdfium2**, **FAISS**, and **Sentence Transformers**.

---

## ✨ Features & Enhancements

1. **Dual-Tier OCR & Multi-Format Parsing**:
   - **PDFs**: Seamlessly extracts digital text layers with `pdfplumber`. If a PDF is a scanned image (or has pages without text), it automatically uses `pypdfium2` to render pages and applies Tesseract OCR.
   - **Images**: PNG, JPG, JPEG, WEBP, BMP, TIFF with automatic contrast enhancement and sharpening.
   - **Word Docs & Text**: Full support for `.docx`, `.txt`, `.md`, `.csv`, `.json`.

2. **Semantic Vector Search (FAISS + MiniLM-L6-v2)**:
   - Chunking with 30-word semantic overlap to preserve context across boundaries.
   - 384-dimensional dense embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
   - FAISS Cosine Similarity index for lightning-fast matching.
   - Calibrated relevance confidence percentage score (0–100%).

3. **Automated Document Intelligence & Entity Extraction**:
   - Automatic detection of:
     - 📧 Email addresses
     - 📞 Phone numbers
     - 📅 Dates
     - 💰 Financial & Currency amounts
     - 🌐 URLs and links
   - Document metadata: Word count, character count, estimated reading time, classification heuristic (Invoice, Resume, Contract, etc.).
   - Automatic 3-bullet extractive summary.

4. **Modern Interactive UI**:
   - Built with Tailwind CSS, FontAwesome icons, and glassmorphic card design.
   - Drag-and-drop file upload with live size & format indicator.
   - Instant 1-click **"Try Sample"** demo with preloaded enterprise invoice.
   - Interactive Q&A: Ask questions repeatedly on the uploaded document without re-uploading!
   - 1-click copy snippet, download extracted text (.TXT), or full structured report (.JSON).

---

## 🚀 How to Run

1. **Activate Python environment & install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Ensure Tesseract OCR is installed**:
   - Default Windows location: `C:\Program Files\Tesseract-OCR\tesseract.exe`
   - If installed elsewhere, add it to PATH or set in `utils/ocr.py`.

3. **Start the Flask Server**:
   ```bash
   python app.py
   ```

4. **Open in Browser**:
   Navigate to [http://127.0.0.1:5000](http://127.0.0.1:5000)

---

## 📂 Project Architecture

```
AI_Doc_Scanner/
│
├── app.py                # Main Flask application with Web & REST API routes
├── requirements.txt      # Project dependencies
├── README.md             # Documentation
│
├── utils/
│   ├── ocr.py            # Multi-tier OCR, PDF image fallback & preprocessors
│   ├── embeddings.py     # SentenceTransformers dense embedding pipeline
│   ├── text_splitter.py  # Overlapping semantic text chunking
│   ├── vector_db.py      # FAISS cosine similarity vector index
│   └── insights.py       # Regex entity extraction & document intelligence
│
└── templates/
    └── index.html        # Interactive modern UI with Tailwind CSS
```
