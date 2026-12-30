"""Explicit private dependency for copied recognition layers; no shared monkey patch."""
from detection.pro_handbook.sam_py_demo import get_book_points as _common
from experiment_ocr_client import start_book_ocr, wait_book_ocr

class _RecognitionCalls:
    def __getattr__(self, name):
        return getattr(_common, name)

    @staticmethod
    def start_ocr_subprocess(shot_dir):
        return start_book_ocr(shot_dir)

    @staticmethod
    def wait_ocr_subprocess(proc, *, timeout=None):
        return wait_book_ocr(proc, timeout=timeout)

current = _RecognitionCalls()
