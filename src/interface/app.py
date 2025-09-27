import sys
from pathlib import Path
from flask import Flask, request, render_template, redirect, url_for
import os
from werkzeug.utils import secure_filename

# Add root to path for imports
BASE_DIR = Path(__file__).parent.parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.rag.rag_system import RAGSystem
from config.config import DATA_DIR, FILE_SIZE_LIMITS, BATCH_SIZE, EMBEDDING_MODEL_CHOICES
from src.utils.helpers import logger

app = Flask(__name__, template_folder='templates')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB limit

# Ensure data directories exist
for subdir in ['docs', 'images', 'audio']:
    (DATA_DIR / subdir).mkdir(parents=True, exist_ok=True)

# Initialize RAG system
rag = RAGSystem()

@app.route('/', methods=['GET', 'POST'])
def index():
    answer = None
    results = None
    query = ""
    if request.method == 'POST':
        query = request.form.get('query', '').strip()
        if query:
            try:
                answer, results = rag.generate_response(query)
                if not results:
                    results = []
            except Exception as e:
                answer = "An error occurred while processing your query. Please try again."
                results = []
        else:
            answer = "Please enter a valid query."
            results = []
    return render_template('index.html', answer=answer, results=results, query=query,
                           text_choice=EMBEDDING_MODEL_CHOICES['text'],
                           image_choice=EMBEDDING_MODEL_CHOICES['image'],
                           audio_choice=EMBEDDING_MODEL_CHOICES['audio'])

@app.route('/upload', methods=['POST'])
def upload_file():
    files = request.files.getlist('file')
    if not files or all(f.filename == '' for f in files):
        return redirect(url_for('index'))

    uploaded_count = 0
    for file in files[:BATCH_SIZE]:  # Limit to BATCH_SIZE
        if file.filename == '':
            continue

        filename = secure_filename(file.filename)
        if not filename:
            continue

        ext = filename.lower().split('.')[-1]
        if ext not in FILE_SIZE_LIMITS:
            logger.warning(f"Unsupported file type: {ext}")
            continue

        # Check file size
        file.seek(0, os.SEEK_END)
        size = file.tell()
        file.seek(0)
        if size > FILE_SIZE_LIMITS[ext]:
            logger.warning(f"File {filename} exceeds size limit")
            continue

        if ext in ['pdf', 'doc', 'docx']:
            file_path = DATA_DIR / 'docs' / filename
            if not file_path.exists():  # Avoid re-processing
                file.save(file_path)
                rag.ingest_pdfs()
                rag.ingest_docs()
                uploaded_count += 1
        elif ext in ['jpg', 'jpeg', 'png']:
            file_path = DATA_DIR / 'images' / filename
            if not file_path.exists():
                file.save(file_path)
                rag.ingest_images()
                uploaded_count += 1
        elif ext in ['mp3', 'wav', 'flac']:
            file_path = DATA_DIR / 'audio' / filename
            if not file_path.exists():
                file.save(file_path)
                rag.ingest_audio()
                uploaded_count += 1

    logger.info(f"Uploaded and ingested {uploaded_count} files")
    return redirect(url_for('index'))

@app.route('/select_models', methods=['POST'])
def select_models():
    text_model = request.form.get('text_model', 'default')
    image_model = request.form.get('image_model', 'default')
    audio_model = request.form.get('audio_model', 'default')

    # Update config choices
    EMBEDDING_MODEL_CHOICES['text'] = text_model
    EMBEDDING_MODEL_CHOICES['image'] = image_model
    EMBEDDING_MODEL_CHOICES['audio'] = audio_model

    # Note: Models are loaded at app start, so changes take effect on next restart
    logger.info(f"Model choices updated: text={text_model}, image={image_model}, audio={audio_model}")
    return redirect(url_for('index'))

@app.route('/files')
def list_files():
    from pathlib import Path
    from config.config import DATA_DIR
    files = []
    for subdir in ['docs', 'images', 'audio']:
        dir_path = DATA_DIR / subdir
        if dir_path.exists():
            for f in dir_path.iterdir():
                if f.is_file():
                    files.append({'path': str(f.relative_to(DATA_DIR.parent)), 'type': subdir[:-1], 'name': f.name})
    return render_template('files.html', files=files)

@app.route('/file/<path:filepath>')
def serve_file(filepath):
    from flask import send_from_directory
    from config.config import DATA_DIR
    return send_from_directory(DATA_DIR.parent, filepath)

if __name__ == '__main__':
    app.run(debug=True)
