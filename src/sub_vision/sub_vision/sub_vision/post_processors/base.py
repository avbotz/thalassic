"""Abstract interface every per-task post-processor implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from sensor_msgs.msg import CameraInfo

    from sub_vision_interfaces.msg import DetectionArray


class TaskPostProcessor(ABC):
    """Adds ``pose``, ``distance_m`` and ``extra`` to one task's 2D detections.

    One instance per task for the node's lifetime, so it may keep state between frames. It must
    not block; heavy one-time setup belongs in ``__init__``.
    """

    @abstractmethod
    def process(
        self,
        detections: DetectionArray,
        rgb_image: np.ndarray,
        camera_info: CameraInfo,
        model_masks: Sequence[np.ndarray | None] | None = None,
    ) -> DetectionArray:
        """Enrich and return the detections.

        Args:
            detections: 2D boxes populated; ``distance_m`` is NaN.
            rgb_image: BGR detection image.
            camera_info: For this frame.
            model_masks: Per detection, in order, its instance mask (uint8 0/255, image-sized)
                from a segmentation model, else ``None``.
        """
        raise NotImplementedError
