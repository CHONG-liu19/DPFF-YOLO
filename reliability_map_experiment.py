# -*- coding: utf-8 -*-
"""Generate a genuine Grad-CAM++ visualization for an Ultralytics YOLO11 model."""

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
import torch
from PIL import Image


# -----------------------------------------------------------------------------
# User configuration
# -----------------------------------------------------------------------------
REPO_PATH = Path(r"D:\PyCharm\柳老师\yolov11-IS-Detect_ASFF")
WEIGHTS_PATH = Path(
    r"D:\PyCharm\柳老师\yolov11-IS-Detect_ASFF\train\SPDConv-IS-NADetect_ASFF\train\weights\best.pt"
)
IMAGE_PATH = Path(r"D:\PyCharm\data\HRSID\images\val\P0135_1200_2000_4200_5000.jpg")
LABEL_PATH = Path(r"D:\PyCharm\data\HRSID\labels\val\P0135_1200_2000_4200_5000.txt")
OUTPUT_PATH = Path(
    r"D:\PyCharm\柳老师\yolov11-IS-Detect_ASFF\heatmap_results\SPDConv-IS-NADetect_ASFF-gradcam++.png"
)

IMAGE_SIZE = 640
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# Standard YOLO11 P3/P4/P5 feature layers immediately before Detect.
# Recheck these indices after changing the model YAML.
TARGET_LAYER_INDICES = [16, 19, 22]

# SSDD contains one ship class, whose class index is normally 0.
TARGET_CLASS_ID = 0
SCORE_THRESHOLD = 0.25
TOP_K_PRE_NMS = 50

# "gt" draws ground-truth boxes, "pred" draws prediction boxes, and "none"
# draws no boxes. Text is disabled by default to avoid covering the CAM.
BOX_SOURCE = "gt"
SHOW_BOX_TEXT = False
NMS_IOU_THRESHOLD = 0.65

# A 2400-pixel image is effectively 600 dpi when placed at no more than 4 in.
OUTPUT_WIDTH_PX = 2400
OUTPUT_DPI = 600
OVERLAY_WEIGHT = 0.50


# The custom repository must be selected before importing ultralytics.
if REPO_PATH.is_dir():
    sys.path.insert(0, str(REPO_PATH))

from ultralytics import YOLO  # noqa: E402
from pytorch_grad_cam import GradCAMPlusPlus  # noqa: E402
from pytorch_grad_cam.utils.image import show_cam_on_image  # noqa: E402


def letterbox(image, new_shape=640, color=(114, 114, 114), scaleup=True):
    """Resize and pad an image while retaining the metadata needed to undo it."""
    old_h, old_w = image.shape[:2]
    if isinstance(new_shape, int):
        new_h, new_w = new_shape, new_shape
    else:
        new_h, new_w = new_shape

    ratio = min(new_h / old_h, new_w / old_w)
    if not scaleup:
        ratio = min(ratio, 1.0)

    resized_w = int(round(old_w * ratio))
    resized_h = int(round(old_h * ratio))
    pad_w = new_w - resized_w
    pad_h = new_h - resized_h
    left = int(round(pad_w / 2 - 0.1))
    right = int(round(pad_w / 2 + 0.1))
    top = int(round(pad_h / 2 - 0.1))
    bottom = int(round(pad_h / 2 + 0.1))

    if (resized_w, resized_h) != (old_w, old_h):
        image = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    image = cv2.copyMakeBorder(
        image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    metadata = {
        "left": left,
        "top": top,
        "resized_w": resized_w,
        "resized_h": resized_h,
        "original_w": old_w,
        "original_h": old_h,
    }
    return image, metadata


class YOLO11CAMModel(torch.nn.Module):
    """Expose YOLO11 predictions as [batch, candidates, 4 + classes]."""

    def __init__(self, model, number_of_classes):
        super().__init__()
        self.model = model
        self.number_of_classes = number_of_classes

    def forward(self, tensor):
        output = self.model(tensor)
        if isinstance(output, (tuple, list)):
            output = output[0]
        if not torch.is_tensor(output) or output.ndim != 3:
            raise RuntimeError(
                "Unexpected YOLO output. Expected a 3-D prediction tensor, "
                f"but received {type(output)} with shape "
                f"{getattr(output, 'shape', None)}."
            )

        expected_channels = 4 + self.number_of_classes
        if output.shape[1] == expected_channels:
            return output.transpose(1, 2)
        if output.shape[2] == expected_channels:
            return output
        raise RuntimeError(
            "Cannot identify the prediction channel dimension: "
            f"shape={tuple(output.shape)}, expected channels={expected_channels}."
        )


class YOLOShipScoreTarget:
    """Aggregate high-confidence pre-NMS ship scores for backpropagation."""

    def __init__(self, class_id=0, score_threshold=0.25, top_k=50):
        self.class_id = class_id
        self.score_threshold = score_threshold
        self.top_k = top_k

    def __call__(self, prediction):
        # prediction: [number of candidates, 4 + number of classes]
        class_scores = prediction[:, 4:]
        if self.class_id is None:
            scores = class_scores.max(dim=1).values
        else:
            if self.class_id >= class_scores.shape[1]:
                raise IndexError(
                    f"TARGET_CLASS_ID={self.class_id} is outside "
                    f"the model's {class_scores.shape[1]} classes."
                )
            scores = class_scores[:, self.class_id]

        valid_scores = scores[scores >= self.score_threshold]
        if valid_scores.numel() == 0:
            # Preserve a differentiable target for difficult images.
            valid_scores = scores.topk(k=1).values

        count = min(self.top_k, valid_scores.numel())
        return valid_scores.topk(k=count).values.sum()


def check_target_layers(model, layer_indices, input_tensor):
    """Verify that every selected layer produces a four-dimensional tensor."""
    shapes = {}
    handles = []

    def make_hook(index):
        def hook(_module, _inputs, output):
            shapes[index] = tuple(output.shape) if torch.is_tensor(output) else type(output)

        return hook

    for index in layer_indices:
        if index < 0 or index >= len(model.model):
            raise IndexError(
                f"Layer index {index} is invalid; this model has {len(model.model)} layers."
            )
        handles.append(model.model[index].register_forward_hook(make_hook(index)))

    try:
        with torch.no_grad():
            model(input_tensor)
    finally:
        for handle in handles:
            handle.remove()

    for index in layer_indices:
        shape = shapes.get(index)
        if not isinstance(shape, tuple) or len(shape) != 4:
            raise RuntimeError(
                f"Layer {index} is not a 4-D feature layer; observed output: {shape}. "
                "Choose layers whose outputs have shape [B, C, H, W]."
            )
        print(f"Target layer {index}: {model.model[index].__class__.__name__}, output={shape}")


def restore_cam_to_original(cam, metadata):
    """Remove LetterBox padding and map the CAM to original image coordinates."""
    left = metadata["left"]
    top = metadata["top"]
    width = metadata["resized_w"]
    height = metadata["resized_h"]
    cropped = cam[top : top + height, left : left + width]
    return cv2.resize(
        cropped,
        (metadata["original_w"], metadata["original_h"]),
        interpolation=cv2.INTER_LINEAR,
    )


def draw_gt_boxes(rgb_image, label_path):
    if not label_path.exists():
        raise FileNotFoundError(f"Ground-truth label does not exist: {label_path}")

    height, width = rgb_image.shape[:2]
    thickness = max(1, round(min(height, width) / 320))
    with label_path.open("r", encoding="utf-8") as label_file:
        for line in label_file:
            values = line.strip().split()
            if len(values) < 5:
                continue
            class_id, x_center, y_center, box_width, box_height = map(float, values[:5])
            x1 = int(round((x_center - box_width / 2) * width))
            y1 = int(round((y_center - box_height / 2) * height))
            x2 = int(round((x_center + box_width / 2) * width))
            y2 = int(round((y_center + box_height / 2) * height))
            x1, x2 = np.clip([x1, x2], 0, width - 1)
            y1, y2 = np.clip([y1, y2], 0, height - 1)
            cv2.rectangle(rgb_image, (x1, y1), (x2, y2), (0, 255, 0), thickness)
            if SHOW_BOX_TEXT:
                cv2.putText(
                    rgb_image,
                    str(int(class_id)),
                    (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )
    return rgb_image


def draw_prediction_boxes(rgb_image, result):
    height, width = rgb_image.shape[:2]
    thickness = max(1, round(min(height, width) / 320))
    if result.boxes is None:
        return rgb_image

    names = result.names
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].detach().cpu().numpy().round().astype(int)
        cv2.rectangle(rgb_image, (x1, y1), (x2, y2), (255, 255, 0), thickness)
        if SHOW_BOX_TEXT:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            name = names[class_id] if isinstance(names, (list, tuple)) else names[class_id]
            cv2.putText(
                rgb_image,
                f"{name} {confidence:.2f}",
                (x1, max(12, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )
    return rgb_image


def save_publication_png(rgb_image, output_path, width_px=2400, dpi=600):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    height, width = rgb_image.shape[:2]
    if width_px and width != width_px:
        output_height = int(round(height * width_px / width))
        rgb_image = cv2.resize(
            rgb_image, (width_px, output_height), interpolation=cv2.INTER_LANCZOS4
        )
    Image.fromarray(rgb_image).save(output_path, format="PNG", dpi=(dpi, dpi))


def main():
    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"Weights do not exist: {WEIGHTS_PATH}")
    if not IMAGE_PATH.exists():
        raise FileNotFoundError(f"Image does not exist: {IMAGE_PATH}")
    if BOX_SOURCE not in {"gt", "pred", "none"}:
        raise ValueError('BOX_SOURCE must be "gt", "pred", or "none".')

    device = torch.device(DEVICE)
    detector = YOLO(str(WEIGHTS_PATH))
    core_model = detector.model.to(device).eval()
    for parameter in core_model.parameters():
        parameter.requires_grad_(True)

    names = core_model.names
    number_of_classes = len(names)

    original_bgr = cv2.imread(str(IMAGE_PATH), cv2.IMREAD_COLOR)
    if original_bgr is None:
        raise FileNotFoundError(f"OpenCV could not read: {IMAGE_PATH}")

    letterboxed_bgr, metadata = letterbox(original_bgr, IMAGE_SIZE)
    letterboxed_rgb = cv2.cvtColor(letterboxed_bgr, cv2.COLOR_BGR2RGB)
    input_tensor = torch.from_numpy(
        np.ascontiguousarray(letterboxed_rgb.transpose(2, 0, 1))
    ).float().div(255.0).unsqueeze(0).to(device)

    check_target_layers(core_model, TARGET_LAYER_INDICES, input_tensor)
    target_layers = [core_model.model[index] for index in TARGET_LAYER_INDICES]
    cam_model = YOLO11CAMModel(core_model, number_of_classes).to(device).eval()
    target = YOLOShipScoreTarget(
        class_id=TARGET_CLASS_ID,
        score_threshold=SCORE_THRESHOLD,
        top_k=TOP_K_PRE_NMS,
    )

    core_model.zero_grad(set_to_none=True)
    cam = GradCAMPlusPlus(model=cam_model, target_layers=target_layers)
    grayscale_cam = cam(input_tensor=input_tensor, targets=[target])[0]
    if hasattr(cam, "activations_and_grads"):
        cam.activations_and_grads.release()

    original_cam = restore_cam_to_original(grayscale_cam, metadata)
    original_cam = np.nan_to_num(original_cam, nan=0.0, posinf=1.0, neginf=0.0)
    cam_min, cam_max = float(original_cam.min()), float(original_cam.max())
    if cam_max > cam_min:
        original_cam = (original_cam - cam_min) / (cam_max - cam_min)
    else:
        original_cam = np.zeros_like(original_cam)

    original_rgb = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)
    image_float = original_rgb.astype(np.float32) / 255.0
    visualization = show_cam_on_image(
        image_float,
        original_cam,
        use_rgb=True,
        image_weight=OVERLAY_WEIGHT,
    )

    if BOX_SOURCE == "gt":
        visualization = draw_gt_boxes(visualization, LABEL_PATH)
    elif BOX_SOURCE == "pred":
        prediction = detector.predict(
            source=str(IMAGE_PATH),
            imgsz=IMAGE_SIZE,
            conf=SCORE_THRESHOLD,
            iou=NMS_IOU_THRESHOLD,
            device=DEVICE,
            verbose=False,
        )[0]
        visualization = draw_prediction_boxes(visualization, prediction)

    save_publication_png(
        visualization,
        OUTPUT_PATH,
        width_px=OUTPUT_WIDTH_PX,
        dpi=OUTPUT_DPI,
    )
    print(f"[OK] Grad-CAM++ saved to: {OUTPUT_PATH}")
    print(f"     Target class: {TARGET_CLASS_ID}, target layers: {TARGET_LAYER_INDICES}")
    print(f"     Output width: {OUTPUT_WIDTH_PX} px, DPI metadata: {OUTPUT_DPI}")


if __name__ == "__main__":
    main()
