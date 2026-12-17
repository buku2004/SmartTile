from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from src.gradcam import make_gradcam, overlay_gradcam
from src.model import create_model

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "models" / "best_model.pth"

st.set_page_config(page_title="SmartTile AI", page_icon="🔎", layout="wide")
st.title("🔎 SmartTile AI")
st.caption("Upload a ceramic tile image for an AI-assisted defect screening.")
st.warning(
    "Academic prototype only — verify results with a person. The model predicts normal vs. "
    "defective; it does not identify defect types. Displayed probabilities are not calibrated."
)


@st.cache_resource
def load_model(checkpoint_path: str, modified_time: float):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = create_model(
        checkpoint["model_name"], len(checkpoint["class_names"]), pretrained=False
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint, device


def get_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def find_defect_class(class_names: list[str]) -> int | None:
    aliases = {"defective", "defect", "damaged", "bad", "faulty", "defeituosa", "defeituosas"}
    for i, name in enumerate(class_names):
        normalized = name.lower().replace(" ", "_").replace("-", "_")
        if normalized in aliases:
            return i
    return None


if not CHECKPOINT.exists():
    st.info("A trained model is needed before you can inspect images.")
    st.markdown(
        "1. Download the original images from the "
        "[Mendeley dataset](https://data.mendeley.com/datasets/47x6jdbr5j/1).\n"
        "2. Use the original `database/amostra/Treino` and `database/amostra/Teste` folders "
        "(do not use `amostra_processada`).\n"
        "3. Prepare the data and train a model using the commands below."
    )
    st.code(
        r"""
python scripts\prepare_data.py --source "D:\ceramics-defects-detection\ceramics-defects-detection\database\amostra\Treino" --test-source "D:\ceramics-defects-detection\ceramics-defects-detection\database\amostra\Teste" --clean
python scripts\train.py
streamlit run app.py
""",
        language="bash",
    )
    st.stop()

model, checkpoint, device = load_model(str(CHECKPOINT), CHECKPOINT.stat().st_mtime)
class_names = checkpoint["class_names"]
defect_index = find_defect_class(class_names)
if defect_index is None:
    st.error(
        "This model's class labels do not identify a defective class. "
        "Use class folders named `defective`/`defeituosas` and `normal`/`normais`."
    )
    st.stop()

uploaded = st.file_uploader(
    "Choose a tile image", type=["jpg", "jpeg", "png", "webp"]
)

if uploaded:
    try:
        image = Image.open(uploaded).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        st.error(f"Could not read the uploaded image: {exc}")
        st.stop()

    tensor = get_transform(checkpoint["image_size"])(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()

    predicted_index = int(np.argmax(probabilities))
    is_defective = predicted_index == defect_index
    verdict = "Defect detected" if is_defective else "No defect detected"
    confidence = float(probabilities[predicted_index])
    defect_probability = float(probabilities[defect_index])

    image_column, result_column = st.columns([1.2, 1])
    with image_column:
        st.image(image, caption="Uploaded tile", use_container_width=True)
    with result_column:
        st.subheader("Inspection result")
        st.metric("Screening result", verdict)
        st.metric("Model confidence", f"{confidence:.1%}")
        st.metric("Estimated defect probability", f"{defect_probability:.1%}")
        st.caption(
            "The model was trained with binary labels, so it cannot say whether a defect "
            "is a crack, deformation, or another type."
        )

    with st.expander("View class probabilities"):
        for name, probability in zip(class_names, probabilities):
            st.progress(float(probability), text=f"{name.replace('_', ' ').title()}: {probability:.1%}")

    if st.checkbox("Show Grad-CAM explanation"):
        try:
            cam = make_gradcam(model, checkpoint["model_name"], tensor, predicted_index)
        except (RuntimeError, ValueError) as exc:
            st.error(f"Could not generate the explanation for this image: {exc}")
        else:
            st.image(
                overlay_gradcam(image, cam),
                caption="Grad-CAM: approximate regions influencing the prediction",
                use_container_width=True,
            )
            st.caption("This visualization is not a precise defect location or segmentation mask.")

st.divider()
st.caption(f"Model: {checkpoint['model_name']} · Device: {device.type.upper()}")
