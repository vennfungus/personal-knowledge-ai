
from app.rag.document_parser import extract_text


# Test TXT
txt_pages = extract_text("tests/sample.txt")

print("=== TXT RESULT ===")
for page in txt_pages:
    print(page)


# Test PDF
pdf_pages = extract_text("tests/sample.pdf")

print("\n=== PDF RESULT ===")
for page in pdf_pages:
    print(f"Page: {page['page_number']}")
    print(page["text"][:200])
    print("---")
