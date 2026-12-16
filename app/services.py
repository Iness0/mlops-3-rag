from threading import Lock

from app.knowledge import embedder


class EmbeddingService:
    def __init__(self):
        self._model = None
        self._lock = Lock()

    def model(self):
        with self._lock:
            if self._model is None:
                self._model = embedder()
            return self._model
