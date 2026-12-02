from dataclasses import dataclass
from typing import Callable, Protocol

from PIL import Image


@dataclass(frozen=True)
class PreparedImage:
    preview: Image.Image
    inference: Image.Image
    # Map xyxy coordinates from the inference image back to the decoded original.
    to_original: Callable[[tuple[float, ...]], tuple[float, ...]]
    label: str


class Preprocessor(Protocol):
    def prepare(self, image: Image.Image) -> PreparedImage: ...


class IdentityPreprocessor:
    def prepare(self, image):
        return PreparedImage(image, image, lambda box: box, "RGB decoding only")
