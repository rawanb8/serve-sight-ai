from time import perf_counter

from core.contracts import ImageAnalysis, Mode
from core.detection import Detector, InferenceOptions
from core.preprocessing import IdentityPreprocessor, Preprocessor


class AnalysisPipeline:
    def __init__(self, mode: Mode, detector: Detector | None = None,
                 preprocessor: Preprocessor | None = None):
        self.mode = mode
        self.detector = detector
        self.preprocessor = preprocessor or IdentityPreprocessor()

    def analyze(self, image, options=InferenceOptions(), timestamp=None):
        start = perf_counter()
        prepared = self.preprocessor.prepare(image)
        detections = ()
        if self.detector is not None:
            detections = self.detector.predict(prepared, options, image.size, timestamp)
            state = "Simulated fixture" if self.mode == Mode.DEMO else "Model inference"
        elif self.mode == Mode.MODEL:
            state = "Integration pending"
        else:
            state = "Detection unavailable for uploads"
        return ImageAnalysis(image, prepared.preview, tuple(detections),
                             (perf_counter() - start) * 1000, state, prepared.label)
