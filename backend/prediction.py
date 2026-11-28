import threading

import numpy as np
from website_export.hybrid_model import predict_tensor

from .gradcam import make_gradcam

# Grad-CAM temporarily hooks into the shared model, so only one request may use it at a time.
_MODEL_LOCK = threading.Lock()


def predict_image(model, image_tensor, threshold=0.50, display_image=None, include_gradcam=True):
    # image_tensor has shape (N, 3, 32, 32)
    with _MODEL_LOCK:
        outputs = predict_tensor(model, image_tensor, threshold=threshold)

    patch_fakes = [o["p_fake"] for o in outputs]
    patch_reals = [o["p_real"] for o in outputs]

    avg_fake = float(np.mean(patch_fakes))
    avg_real = float(np.mean(patch_reals))
    peak_fake = float(np.max(patch_fakes))

    # Decision boundary: mean P(Fake) >= the configured threshold.
    is_ai = avg_fake >= threshold
    label = "AI-GENERATED" if is_ai else "REAL"
    other_label = "REAL" if is_ai else "AI-GENERATED"

    confidence = avg_fake if is_ai else avg_real

    # Average branch weights across patches
    branch_weights = {}
    for o in outputs:
        for b, w in o.get("branch_weights", {}).items():
            branch_weights[b] = branch_weights.get(b, 0.0) + (w / len(outputs))

    if is_ai:
        explanation = (
            f"Synthetic AI artifacts detected across multi-patch inspection (Mean: {avg_fake*100:.1f}%, Peak: {peak_fake*100:.1f}%)."
        )
    else:
        explanation = (
            f"Natural camera noise and organic textures verified (Real probability: {avg_real*100:.1f}%)."
        )

    grad_cam, grad_cam_status, grad_cam_note = None, "unavailable", None
    if include_gradcam and display_image is not None:
        try:
            # index 0 is the whole image squeezed to 32 x 32; explain the class that was predicted
            with _MODEL_LOCK:
                grad_cam, grad_cam_note = make_gradcam(
                    model, image_tensor[0:1], display_image, target_class=1 if is_ai else 0
                )
            grad_cam_status = "available" if grad_cam else "unavailable"
            if grad_cam:
                grad_cam_note = (
                    "Warmer areas pushed the model more strongly toward its "
                    f"{label} prediction. Computed on the Patch-CNN branch."
                )
        except Exception as exc:  # never let the explanation break the prediction
            print(f"[Grad-CAM] failed: {exc!r}")
            grad_cam, grad_cam_status = None, "error"
            grad_cam_note = "Grad-CAM could not be generated for this image."

    return {
        "status": "completed",
        "label": label,
        "confidence_percent": round(confidence * 100, 2),
        "real_probability": round(avg_real, 4),
        "ai_probability": round(avg_fake, 4),
        "explanation": explanation,
        "branch_weights": branch_weights,
        "grad_cam": grad_cam,
        "grad_cam_status": grad_cam_status,
        "grad_cam_note": grad_cam_note,
        "alternative_label": other_label,
    }
