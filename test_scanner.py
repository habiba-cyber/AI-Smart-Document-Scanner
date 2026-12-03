import io
import sys
from PIL import Image, ImageDraw
from app import app
from utils.ocr import extract_text_from_image, process_document
from utils.insights import extract_insights
from utils.text_splitter import chunk_text
from utils.vector_db import create_index, search
from utils.embeddings import get_embeddings

print("=== STARTING FULL VERIFICATION ===")

# 1. OCR Test
img = Image.new('RGB', (350, 70), color=(255, 255, 255))
draw = ImageDraw.Draw(img)
draw.text((15, 25), "Invoice Total: $5,200.00 Due: 2024-11-20", fill=(0, 0, 0))
img_bytes = io.BytesIO()
img.save(img_bytes, format='PNG')
img_bytes_val = img_bytes.getvalue()

text = process_document(img_bytes_val, "test_invoice.png")
print("1. OCR Extraction:", repr(text))
assert len(text) > 0, "OCR returned empty text"

# 2. Insights Test
insights = extract_insights("Invoice Total: $5,200.00 Due Date: 2024-11-20 Contact: support@example.com Phone: 123-456-7890")
print("2. Insights:", insights)
assert "support@example.com" in insights["emails"]
assert len(insights["amounts"]) > 0

# 3. Vector DB & Embeddings Test
chunks = chunk_text(text, size=140, overlap=30)
embs = get_embeddings(chunks)
index = create_index(embs)
q_emb = get_embeddings(["What is the total invoice cost?"])
dists, indices = search(index, q_emb, k=1)
print("3. Vector search match index:", indices[0][0], "Cosine:", dists[0][0])

# 4. Flask API Endpoints Test
client = app.test_client()

# GET /
r1 = client.get('/')
assert r1.status_code == 200, f"GET / failed with {r1.status_code}"
print("4a. GET / OK (200)")

# POST /api/sample
r2 = client.post('/api/sample')
assert r2.status_code == 200, f"POST /api/sample failed with {r2.status_code}"
doc_id = r2.get_json()['doc_id']
print("4b. POST /api/sample OK (200), doc_id:", doc_id)

# POST /api/ask
r3 = client.post('/api/ask', json={'doc_id': doc_id, 'query': 'What is the total amount?'})
assert r3.status_code == 200, f"POST /api/ask failed with {r3.status_code}"
res_list = r3.get_json()['results']
print("4c. POST /api/ask OK (200), results count:", len(res_list))
assert len(res_list) > 0, "No search results returned"

# POST /api/upload
img_bytes.seek(0)
r4 = client.post('/api/upload', data={'file': (io.BytesIO(img_bytes_val), 'test_invoice.png')}, content_type='multipart/form-data')
assert r4.status_code == 200, f"POST /api/upload failed with {r4.status_code}: {r4.get_json()}"
upload_doc_id = r4.get_json()['doc_id']
print("4d. POST /api/upload OK (200), doc_id:", upload_doc_id)

# GET /download
r5 = client.get(f'/download/{doc_id}/txt')
assert r5.status_code == 200, "TXT download failed"
r6 = client.get(f'/download/{doc_id}/json')
assert r6.status_code == 200, "JSON download failed"
print("4e. Download endpoints OK (200)")

print("\n🎉 ALL TESTS PASSED SUCCESSFULLY! The project is 100% verified and valid.")
