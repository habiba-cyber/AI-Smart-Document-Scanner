import os
import sys
import uuid
import time
import json
import socket
import numpy as np
from flask import Flask, render_template, request, jsonify, Response

from utils.ocr import process_document
from utils.embeddings import get_embeddings
from utils.vector_db import create_index, search
from utils.text_splitter import chunk_text
from utils.insights import extract_insights

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32MB max upload limit

# In-memory document storage for fast interactive Q&A without re-uploading
DOCUMENTS = {}
MAX_STORED_DOCS = 50

# Pre-packaged sample document for immediate testing
SAMPLE_DOCUMENT = """INVOICE & SERVICE CONTRACT
Acme Technologies Global Inc.
104 Innovation Way, Suite 400, San Francisco, CA 94105
Contact Email: billing@acmetech.io | Phone: +1-415-555-0199
Website: https://acmetech.io

Invoice Number: INV-2024-8921
Issue Date: 15 October 2024
Due Date: 15 November 2024
Billed To: Apex Digital Solutions LLC
Representative: Sarah Jenkins (sarah.jenkins@apexdigital.com)
Billing Contact Phone: +1-212-555-0143

Scope of Services:
1. Cloud Architecture & AI Vector Database Setup
   - Deployment of high-throughput vector search infrastructure (FAISS & Sentence Transformers).
   - Multi-tenant indexing pipeline with automated OCR preprocessing.
   - Subtotal: $4,500.00

2. Intelligent OCR & Document Parsing Engine
   - Integration of Tesseract OCR with adaptive image enhancement.
   - Dual-engine fallback for scanned PDFs and multi-format document support (DOCX, PNG, PDF).
   - Subtotal: $3,200.00

3. Security Compliance & Data Governance Audit
   - End-to-end data sanitization, entity scrubbing, and zero-retention encryption.
   - Subtotal: $1,800.00

Summary of Charges:
- Subtotal: $9,500.00
- State Tax (8.5%): $807.50
- Total Amount Due: $10,307.50 USD

Payment Terms and Instructions:
Please wire funds directly to Acme Global Treasury Account within 30 days of invoice date.
Late payments will incur a 1.5% compounding fee per month.
All intellectual property developed under Schedule A belongs exclusively to Apex Digital Solutions upon full payment.
For disputes, contact legal@acmetech.io or call our support line +1-415-555-0199.
"""


def calculate_relevance_score(cosine_sim: float) -> float:
    """Calibrates bi-encoder cosine similarity to an intuitive 0-100% confidence metric."""
    s = float(cosine_sim)
    if s >= 0.5:
        score = 85.0 + min(14.0, (s - 0.5) * 30.0)
    elif s >= 0.25:
        score = 65.0 + (s - 0.25) * 80.0
    elif s >= 0.10:
        score = 40.0 + (s - 0.10) * 166.0
    else:
        score = max(5.0, s * 400.0)
    return round(min(99.5, max(5.0, score)), 1)


def cleanup_old_docs():
    """Ensure in-memory cache does not exceed MAX_STORED_DOCS."""
    if len(DOCUMENTS) > MAX_STORED_DOCS:
        oldest_id = min(DOCUMENTS.keys(), key=lambda k: DOCUMENTS[k].get("timestamp", 0))
        del DOCUMENTS[oldest_id]


def process_and_index_text(text: str, filename: str):
    """Chunks text, builds embeddings & FAISS index, and extracts insights."""
    chunks = chunk_text(text, size=140, overlap=30)
    if not chunks:
        chunks = [text]

    embeddings = get_embeddings(chunks)
    index = create_index(embeddings)
    insights = extract_insights(text)

    doc_id = str(uuid.uuid4())
    DOCUMENTS[doc_id] = {
        "id": doc_id,
        "filename": filename,
        "text": text,
        "chunks": chunks,
        "index": index,
        "insights": insights,
        "timestamp": time.time()
    }
    cleanup_old_docs()
    return doc_id, insights, chunks


@app.route("/", methods=["GET", "POST"])
def index():
    """
    Main page handler. Supports traditional POST form as well as serving
    the interactive UI.
    """
    text = ""
    result = []
    query = ""
    error = None
    doc_id = None
    insights = None
    chunk_count = 0

    if request.method == "POST":
        file = request.files.get("file")
        query = request.form.get("query", "").strip()

        if not file or file.filename == "":
            error = "Please select a file to upload."
            return render_template("index.html", text="", result=[], error=error)

        filename = file.filename
        try:
            file_bytes = file.read()
            text = process_document(file_bytes, filename)
            doc_id, insights, chunks = process_and_index_text(text, filename)
            chunk_count = len(chunks)

            if query:
                doc_data = DOCUMENTS[doc_id]
                q_vec = get_embeddings([query])
                distances, indices = search(doc_data["index"], q_vec, k=4)
                
                for dist, idx in zip(distances[0], indices[0]):
                    if 0 <= idx < len(chunks):
                        score_pct = calculate_relevance_score(dist)
                        result.append({"chunk": chunks[idx], "score": score_pct})

        except Exception as e:
            error = str(e)
            return render_template("index.html", text="", result=[], error=error)

    return render_template(
        "index.html",
        text=text,
        result=result,
        error=error,
        doc_id=doc_id,
        query=query,
        insights=insights,
        chunk_count=chunk_count
    )


@app.route("/api/upload", methods=["POST"])
def api_upload():
    """Async API endpoint to upload and process a document."""
    file = request.files.get("file")
    if not file or file.filename == "":
        return jsonify({"success": False, "error": "No file selected."}), 400

    filename = file.filename
    try:
        file_bytes = file.read()
        text = process_document(file_bytes, filename)
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

    doc_id, insights, chunks = process_and_index_text(text, filename)

    return jsonify({
        "success": True,
        "doc_id": doc_id,
        "filename": filename,
        "text": text,
        "chunk_count": len(chunks),
        "chunks": chunks[:10],
        "insights": insights
    })


@app.route("/api/sample", methods=["POST"])
def api_sample():
    """Load sample document for instant 1-click testing."""
    filename = "Sample_Enterprise_Invoice.txt"
    doc_id, insights, chunks = process_and_index_text(SAMPLE_DOCUMENT, filename)
    return jsonify({
        "success": True,
        "doc_id": doc_id,
        "filename": filename,
        "text": SAMPLE_DOCUMENT,
        "chunk_count": len(chunks),
        "chunks": chunks[:10],
        "insights": insights
    })


@app.route("/api/ask", methods=["POST"])
def api_ask():
    """Async semantic Q&A search endpoint."""
    data = request.get_json(silent=True) or {}
    doc_id = data.get("doc_id")
    query = data.get("query", "").strip()
    top_k = int(data.get("top_k", 4))

    if not doc_id or doc_id not in DOCUMENTS:
        return jsonify({"success": False, "error": "Document session expired or not found. Please upload again."}), 404

    if not query:
        return jsonify({"success": False, "error": "Please provide a query."}), 400

    doc = DOCUMENTS[doc_id]
    q_vec = get_embeddings([query])
    distances, indices = search(doc["index"], q_vec, k=top_k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if 0 <= idx < len(doc["chunks"]):
            score_pct = calculate_relevance_score(dist)
            results.append({
                "chunk_id": int(idx),
                "text": doc["chunks"][idx],
                "confidence": score_pct
            })

    return jsonify({
        "success": True,
        "query": query,
        "results": results
    })


@app.route("/download/<doc_id>/<format_type>")
def download_doc(doc_id, format_type):
    """Download document content as text or JSON."""
    if doc_id not in DOCUMENTS:
        return "Document not found", 404

    doc = DOCUMENTS[doc_id]
    if format_type == "txt":
        return Response(
            doc["text"],
            mimetype="text/plain",
            headers={"Content-Disposition": f"attachment;filename=extracted_{doc['filename']}.txt"}
        )
    elif format_type == "json":
        export_data = {
            "filename": doc["filename"],
            "insights": doc["insights"],
            "full_text": doc["text"],
            "chunks_count": len(doc["chunks"])
        }
        return Response(
            json.dumps(export_data, indent=2),
            mimetype="application/json",
            headers={"Content-Disposition": f"attachment;filename=analysis_{doc['filename']}.json"}
        )
    return "Unsupported format", 400


def get_available_port(preferred_port=5000):
    """Check if preferred port is free; if not, find the next available port."""
    candidate_ports = [preferred_port, 5050, 8000, 8080, 5001, 5002]
    for port in candidate_ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(('127.0.0.1', port))
                return port
            except OSError:
                continue
    return preferred_port


if __name__ == "__main__":
    port = get_available_port(5000)
    print("\n" + "=" * 60)
    print("   AI SMART DOCUMENT SCANNER & SEMANTIC Q&A ENGINE")
    print("=" * 60)
    print(f" * Server is LIVE and ready!")
    print(f" * Open your browser at: http://127.0.0.1:{port}")
    print("=" * 60 + "\n")
    
    # use_reloader=False prevents double-instantiation and socket collision on Windows
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)
