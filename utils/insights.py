import re
import math
from collections import Counter

def extract_insights(text: str) -> dict:
    """
    Extract key document metrics, structured entities, and a concise summary.
    """
    if not text:
        return {}

    words = text.split()
    word_count = len(words)
    char_count = len(text)
    # Average reading speed is ~200 words per minute
    reading_time_mins = max(1, math.ceil(word_count / 200)) if word_count > 0 else 0

    # 1. Regex Entity Extraction
    # Emails
    email_pattern = r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+'
    emails = list(dict.fromkeys(re.findall(email_pattern, text)))

    # Phone numbers
    phone_pattern = r'(?:(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{2,4}\)?[-.\s]?)?\d{3,4}[-.\s]?\d{3,4})'
    raw_phones = re.findall(phone_pattern, text)
    # Filter out pure numbers that look like zip codes or years
    phones = []
    for p in raw_phones:
        digits = re.sub(r'\D', '', p)
        if 10 <= len(digits) <= 13 and p.strip() not in phones:
            phones.append(p.strip())

    # Dates
    date_patterns = [
        r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',
        r'\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b',
        r'\b\d{1,2} (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{4}\b'
    ]
    dates = []
    for pattern in date_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for m in matches:
            if m not in dates:
                dates.append(m)

    # Monetary / Currency Amounts
    currency_pattern = r'(?:[\$€£₹]|USD|EUR|GBP|INR)\s?\d+(?:,\d{3})*(?:\.\d{1,2})?'
    amounts = list(dict.fromkeys(re.findall(currency_pattern, text)))

    # URLs
    url_pattern = r'https?://[^\s/$.?#].[^\s]*'
    urls = list(dict.fromkeys(re.findall(url_pattern, text)))

    # 2. Document Type Detection heuristic
    text_lower = text.lower()
    doc_type = "General Document"
    if any(k in text_lower for k in ["invoice", "bill to", "due date", "subtotal", "tax invoice", "balance due"]):
        doc_type = "Invoice / Receipt"
    elif any(k in text_lower for k in ["curriculum vitae", "resume", "work experience", "education", "skills", "projects"]):
        doc_type = "Resume / CV"
    elif any(k in text_lower for k in ["agreement", "contract", "parties", "hereby", "terms and conditions", "governing law"]):
        doc_type = "Legal / Contract"
    elif any(k in text_lower for k in ["abstract", "introduction", "methodology", "references", "results", "conclusion"]):
        doc_type = "Research / Report"
    elif any(k in text_lower for k in ["prescription", "diagnosis", "patient", "hospital", "clinic", "doctor"]):
        doc_type = "Medical Record"

    # 3. Key Sentences / Extractive Summary
    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if len(s.strip().split()) >= 6]

    summary = []
    if sentences:
        # Score sentences based on word frequency
        stop_words = set([
            "the", "is", "at", "which", "on", "and", "a", "an", "in", "to", "of", "for", "with", "as", "by", "that", "this"
        ])
        word_freq = Counter([w.lower() for w in words if w.lower() not in stop_words and len(w) > 2])
        
        scored_sentences = []
        for s in sentences[:40]: # Evaluate first 40 sentences
            score = sum(word_freq.get(w.lower(), 0) for w in s.split())
            scored_sentences.append((score, s))
            
        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        # Pick top 3-4 distinct sentences preserving roughly original flow
        top_candidates = [s for _, s in scored_sentences[:4]]
        # Sort in original order
        summary = [s for s in sentences if s in top_candidates][:3]

    return {
        "word_count": word_count,
        "char_count": char_count,
        "reading_time_mins": reading_time_mins,
        "document_type": doc_type,
        "emails": emails[:8],
        "phones": phones[:8],
        "dates": dates[:8],
        "amounts": amounts[:8],
        "urls": urls[:8],
        "summary": summary
    }
