import os
import io
import shutil
from PIL import Image, ImageEnhance, ImageFilter
import pytesseract
import pdfplumber
import pypdfium2 as pdfium
import docx

# Configure Tesseract path across standard locations
default_paths = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    shutil.which("tesseract")
]
for p in default_paths:
    if p and os.path.exists(p):
        pytesseract.pytesseract.tesseract_cmd = p
        break


def preprocess_image(image: Image.Image) -> Image.Image:
    """Preprocess PIL image for optimal OCR extraction."""
    try:
        if image.mode in ("RGBA", "P", "LA"):
            image = image.convert("RGB")
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(1.4)
        image = image.filter(ImageFilter.SHARPEN)
    except Exception:
        pass
    return image


def extract_text_from_image(image: Image.Image) -> str:
    """Extract text from a PIL Image using Tesseract OCR with automatic fallback."""
    try:
        text = pytesseract.image_to_string(image).strip()
    except pytesseract.TesseractNotFoundError:
        raise RuntimeError("Tesseract OCR is not installed or not found at C:\\Program Files\\Tesseract-OCR\\tesseract.exe. Please install Tesseract or check the path.")
    except Exception as e:
        text = ""

    # If text is too short, attempt with preprocessed image
    if len(text) < 15:
        try:
            enhanced = preprocess_image(image)
            text_enhanced = pytesseract.image_to_string(enhanced).strip()
            if len(text_enhanced) > len(text):
                text = text_enhanced
        except Exception:
            pass
            
    return text


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract text from PDF.
    Uses digital text layer first. If a page is scanned/image-only,
    it automatically falls back to OCR using pypdfium2 and Tesseract.
    """
    extracted_pages = []
    needs_ocr = False
    
    # Pass 1: Try digital text extraction with pdfplumber
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                page_text = (page.extract_text() or "").strip()
                if not page_text:
                    needs_ocr = True
                extracted_pages.append(page_text)
    except Exception:
        needs_ocr = True

    # If digital extraction yielded insufficient text, OCR pages via pypdfium2
    full_text = "\n\n".join(p for p in extracted_pages if p)
    if needs_ocr or len(full_text.split()) < 15:
        ocr_pages = []
        try:
            pdf_doc = pdfium.PdfDocument(file_bytes)
            for i in range(len(pdf_doc)):
                if i < len(extracted_pages) and len(extracted_pages[i].split()) >= 15:
                    ocr_pages.append(extracted_pages[i])
                else:
                    page = pdf_doc.get_page(i)
                    pil_img = page.render(scale=2.0).to_pil()
                    page_ocr = extract_text_from_image(pil_img)
                    ocr_pages.append(page_ocr)
            full_text = "\n\n".join(p for p in ocr_pages if p)
        except Exception:
            pass

    return full_text


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract text from Word .docx file."""
    try:
        doc = docx.Document(io.BytesIO(file_bytes))
        full_text = []
        for para in doc.paragraphs:
            if para.text.strip():
                full_text.append(para.text.strip())
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    full_text.append(row_text)
        return "\n\n".join(full_text)
    except Exception as e:
        raise RuntimeError(f"Failed to read Word document: {str(e)}")


def extract_text_from_txt(file_bytes: bytes) -> str:
    """Extract text from plain text file."""
    for enc in ("utf-8", "utf-16", "latin-1", "cp1252"):
        try:
            return file_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return file_bytes.decode("utf-8", errors="ignore")


def process_document(file_bytes: bytes, filename: str) -> str:
    """Unified document processing handler based on extension."""
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    filename_lower = filename.lower()
    
    if filename_lower.endswith(".pdf"):
        text = extract_text_from_pdf(file_bytes)
        
    elif filename_lower.endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff")):
        try:
            image = Image.open(io.BytesIO(file_bytes))
        except Exception as e:
            raise ValueError("Invalid or corrupted image file.")
        text = extract_text_from_image(image)
        
    elif filename_lower.endswith(".docx"):
        text = extract_text_from_docx(file_bytes)
        
    elif filename_lower.endswith((".txt", ".md", ".csv", ".json")):
        text = extract_text_from_txt(file_bytes)
        
    else:
        raise ValueError("Unsupported file format. Please upload PDF, Image, Word DOCX, or TXT file.")

    if not text.strip():
        raise ValueError("No readable text could be found in this document. If this is a photo/scan, please ensure it has clear readable text.")

    return text
