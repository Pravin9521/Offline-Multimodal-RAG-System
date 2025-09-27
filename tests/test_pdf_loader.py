import sys
from pathlib import Path
import unittest
import tempfile
import os

# Add src folder to sys.path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from ingestion.pdf_doc_loader import PDFLoader, DocLoader
import fitz  # PyMuPDF
from docx import Document

class TestPDFLoader(unittest.TestCase):
    def test_load_non_existent_dir(self):
        loader = PDFLoader(pdf_dir=Path("non_existent_dir"))
        with self.assertRaises(FileNotFoundError):
            loader.load_pdfs()

    def test_load_empty_dir(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            loader = PDFLoader(pdf_dir=Path(temp_dir))
            texts = loader.load_pdfs()
            self.assertEqual(texts, {})

    def test_load_valid_pdf(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create a sample PDF
            pdf_path = Path(temp_dir) / "sample.pdf"
            doc = fitz.open()
            page = doc.new_page()
            page.insert_text((72, 72), "This is a test PDF for RAG system.")
            doc.save(str(pdf_path))
            doc.close()

            # Load the PDF
            loader = PDFLoader(pdf_dir=Path(temp_dir))
            texts = loader.load_pdfs()
            self.assertEqual(len(texts), 1)
            filename = list(texts.keys())[0]
            self.assertTrue(filename.endswith('.pdf'))
            self.assertIn("This is a test PDF for RAG system.", texts[filename])


class TestDocLoader(unittest.TestCase):
    def test_load_non_existent_dir(self):
        loader = DocLoader(doc_dir=Path("non_existent_dir"))
        with self.assertRaises(FileNotFoundError):
            loader.load_docs()

    def test_load_empty_dir(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            loader = DocLoader(doc_dir=Path(temp_dir))
            texts = loader.load_docs()
            self.assertEqual(texts, {})

    def test_load_valid_docx(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create a sample DOCX
            docx_path = Path(temp_dir) / "sample.docx"
            doc = Document()
            doc.add_paragraph("This is a test DOCX for RAG system.")
            doc.add_paragraph("Second paragraph with more text.")
            doc.save(str(docx_path))

            # Load the DOCX
            loader = DocLoader(doc_dir=Path(temp_dir))
            texts = loader.load_docs()
            self.assertEqual(len(texts), 1)
            filename = list(texts.keys())[0]
            self.assertTrue(filename.endswith('.docx'))
            self.assertIn("This is a test DOCX for RAG system.", texts[filename])
            self.assertIn("Second paragraph with more text.", texts[filename])

if __name__ == "__main__":
    unittest.main()
