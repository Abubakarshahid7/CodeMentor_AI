"""Lightweight loader tests (no model download required)."""
import sys
import unittest
from pathlib import Path
from io import BytesIO
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_loader import load_documents, demo_files
from docx import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

class TestDocuments(unittest.TestCase):
    def test_bundled_notes(self):
        chunks, errors = load_documents(demo_files())
        self.assertEqual(len({c.source for c in chunks}), 10)
        self.assertGreaterEqual(len(chunks), 30)
        self.assertFalse(errors)

    def test_text_upload(self):
        chunks, errors = load_documents([("extra.txt", b"Python lists are mutable.")])
        self.assertFalse(errors)
        self.assertEqual(chunks[0].source, "extra.txt")

    def test_docx_upload(self):
        document = Document()
        document.add_paragraph("A Python function returns a value.")
        memory = BytesIO()
        document.save(memory)
        chunks, errors = load_documents([("extra.docx", memory.getvalue())])
        self.assertFalse(errors)
        self.assertIn("function", chunks[0].text)

    def test_pdf_upload(self):
        # Create a real PDF page with a text stream and Helvetica resource.
        writer = PdfWriter()
        page = writer.add_blank_page(width=612, height=792)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"):
                       DictionaryObject({NameObject("/F1"): writer._add_object(font)})})
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 12 Tf 50 700 Td (Python dictionaries store keys.) Tj ET")
        page[NameObject("/Contents")] = writer._add_object(stream)
        memory = BytesIO()
        writer.write(memory)
        chunks, errors = load_documents([("extra.pdf", memory.getvalue())])
        self.assertFalse(errors)
        self.assertEqual(chunks[0].section, "Page 1")
        self.assertIn("dictionaries", chunks[0].text)

    def test_error_handling(self):
        chunks, errors = load_documents([("bad.exe", b"abc"), ("empty.txt", b"")])
        self.assertFalse(chunks)
        self.assertEqual(len(errors), 2)

if __name__ == "__main__":
    unittest.main(verbosity=2)
