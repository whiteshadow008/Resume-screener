import os
import uuid
import datetime
import shutil
import zipfile
import PyPDF2
import docx
import pandas as pd
import gdown
import re
import logging

logger = logging.getLogger("ingestion")

class IngestionEngine:
    def __init__(self, upload_dir="./uploads"):
        self.upload_dir = upload_dir
        os.makedirs(self.upload_dir, exist_ok=True)

    def validate_input(self, path):
        if not os.path.exists(path):
            return False, "Path does not exist"
        return True, "Valid"

    def discover_files(self, path):
        """Fast file discovery."""
        files = []
        if os.path.isfile(path):
            files.append(path)
        else:
            for root, dirs, filenames in os.walk(path):
                for filename in filenames:
                    ext = filename.split(".")[-1].lower()
                    if ext in ["pdf", "docx", "txt", "zip"]:
                        files.append(os.path.join(root, filename))
        return files

    def extract_metadata(self, file_path, source="local"):
        import hashlib
        stats = os.stat(file_path)
        
        # Generate stable student_id based on file content hash 
        # This allows re-uploads to update existing records instead of creating duplicates
        sha256_hash = hashlib.sha256()
        try:
            with open(file_path, "rb") as f:
                for byte_block in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(byte_block)
            stable_id = sha256_hash.hexdigest()[:16] # 16 chars is enough for uniqueness in this scope
        except:
            stable_id = str(uuid.uuid4())[:16]

        return {
            "student_id": stable_id,
            "file_name": os.path.basename(file_path),
            "file_type": file_path.split(".")[-1].lower(),
            "file_size": stats.st_size,
            "upload_timestamp": datetime.datetime.utcnow().isoformat(),
            "source_location": source
        }

    def extract_text(self, file_path):
        """Text extraction with speed optimizations and defensive checks."""
        text = ""
        ext = file_path.split(".")[-1].lower()
        
        try:
            if ext == "pdf":
                with open(file_path, "rb") as f:
                    pdf = PyPDF2.PdfReader(f)
                    # Limit extraction to first 10 pages for speed in massive batches
                    # Most resumes aren't longer than 3-5 pages
                    for i, page in enumerate(pdf.pages):
                        if i > 10: break 
                        page_text = page.extract_text()
                        if page_text:
                            text += page_text + "\n"
                        
                        # Hyperlink extraction
                        try:
                            if "/Annots" in page:
                                for annot in page["/Annots"]:
                                    obj = annot.get_object()
                                    if "/A" in obj and "/URI" in obj["/A"]:
                                        uri = obj["/A"]["/URI"]
                                        if uri: text += f" {uri} \n"
                        except: pass
                
                # Smart OCR Check: only if truly empty and tiny file size (likely scanned)
                if not text.strip() and os.path.getsize(file_path) > 10000:
                    try:
                        import pytesseract
                        from pdf2image import convert_from_path
                        # Low DPI for faster OCR
                        images = convert_from_path(file_path, dpi=150)
                        for img in images[:3]: # Only first 3 pages
                            text += pytesseract.image_to_string(img) + "\n"
                    except Exception as e:
                        text = f"[OCR Failed: {str(e)}]"
                    
            elif ext == "docx":
                doc = docx.Document(file_path)
                text = "\n".join([para.text for para in doc.paragraphs])
                
            elif ext in ["xlsx", "xls"]:
                # Fast read first sheet only
                df = pd.read_excel(file_path, nrows=500)
                text = df.to_string()
            
            elif ext == "txt":
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read(50000) # Cap at 50k chars for sanity

            return self.normalize_text(text)
        except Exception as e:
            return f"Error extracting text: {str(e)}"

    def normalize_text(self, text):
        if not text: return ""
        # Remove repeated spaces/tabs but keep single newlines to preserve structure
        text = re.sub(r'[ \t]+', ' ', text)
        # Collapse multiple newlines into double newlines for paragraph consistency
        text = re.sub(r'\n\s*\n', '\n\n', text)
        return text.strip()

    def process_batch(self, input_path, source_type="local"):
        """High-speed batch ingestion."""
        results = []
        files = self.discover_files(input_path)
        logger.info(f"Ingesting {len(files)} items...")
        
        for f in files:
            try:
                ext = f.split(".")[-1].lower()
                if ext == "zip":
                    extract_path = os.path.join(self.upload_dir, f"extracted_{uuid.uuid4()}")
                    os.makedirs(extract_path, exist_ok=True)
                    with zipfile.ZipFile(f, 'r') as zip_ref:
                        zip_ref.extractall(extract_path)
                    results.extend(self.process_batch(extract_path, source_type=f"zip:{f}"))
                    continue

                metadata = self.extract_metadata(f, source=source_type)
                text = self.extract_text(f)
                
                results.append({
                    "student_id": metadata["student_id"],
                    "file_name": metadata["file_name"],
                    "file_path": f,  # Full path for persistence logic
                    "file_type": metadata["file_type"],
                    "source": metadata["source_location"],
                    "resume_text": text,
                    "file_size": metadata["file_size"],
                    "upload_timestamp": metadata["upload_timestamp"],
                    "status": "success" if text and "Error" not in text else "failed"
                })
            except Exception as e:
                logger.error(f"Ingestion fail: {f} -> {e}")
            
        return results

    def handle_gdrive(self, link):
        temp_dir = os.path.join(self.upload_dir, f"gdrive_{uuid.uuid4()}")
        os.makedirs(temp_dir, exist_ok=True)
        try:
            output = gdown.download_folder(link, output=temp_dir, quiet=False, fuzzy=True)
            if not output:
                output = gdown.download(link, os.path.join(temp_dir, "resume_drive"), quiet=False, fuzzy=True)
            return self.process_batch(temp_dir, source_type=f"gdrive:{link}")
        except Exception as e:
            return [{"status": "failed", "error": str(e)}]
