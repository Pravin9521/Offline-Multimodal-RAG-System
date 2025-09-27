from .pdf_doc_loader import PDFLoader, DocLoader, TxtLoader

try:
    from .image_loader import ImageLoader
    _image_available = True
except ImportError:
    _image_available = False

try:
    from .audio_loader import AudioLoader
    _audio_available = True
except ImportError:
    _audio_available = False

__all__ = ["PDFLoader", "DocLoader", "TxtLoader"]
if _image_available:
    __all__.append("ImageLoader")
if _audio_available:
    __all__.append("AudioLoader")
