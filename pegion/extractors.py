from docx import Document
import pdfplumber


def extract_text_from_pdf(pdf_path: str) -> str:
    try:
        parts = []
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    parts.append(text)
        return "\n".join(parts)
    except Exception as exc:
        return f"Error extracting text from PDF: {exc}"


def extract_text_from_txt(txt_path: str) -> str:
    try:
        with open(txt_path, "r", encoding="utf-8") as file:
            return file.read()
    except Exception as exc:
        return f"Error extracting text from TXT: {exc}"


def extract_text_from_docx(docx_path: str) -> str:
    try:
        doc = Document(docx_path)
        return "\n".join(para.text for para in doc.paragraphs)
    except Exception as exc:
        return f"Error extracting text from DOCX: {exc}"


def extract_text_from_image(image_path: str) -> str:
    try:
        from PIL import Image
        import pytesseract

        return pytesseract.image_to_string(Image.open(image_path)).strip()
    except ImportError:
        return ""
    except Exception as exc:
        return f"Error extracting text from image: {exc}"


def extract_text(path: str, ext: str) -> str:
    if ext == ".pdf":
        return extract_text_from_pdf(path)
    if ext == ".txt":
        return extract_text_from_txt(path)
    if ext == ".docx":
        return extract_text_from_docx(path)
    if ext in (".png", ".jpg", ".jpeg"):
        return extract_text_from_image(path)
    return ""


def chunk_text_by_line(text: str) -> list[str]:
    return [line.strip() for line in text.split("\n") if line.strip()]
