import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchvision.models.segmentation import deeplabv3_resnet50
from satellite_fetch import fetch_satellite_image
from datetime import date

st.set_page_config(
    page_title="AI Satellite Segmentation",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------- SIDEBAR ---------------- #
st.sidebar.markdown("""
## AI-Driven Satellite Image Segmentation 🛰️

### About the Model
- **Architecture**: DeepLabV3 with ResNet50 Backbone
- **Classes**: 6 semantic classes
""")

with st.sidebar:
    col1,col2,col3 = st.columns(3)
    with col1:
        st.color_picker('Buildings', '#191970')
    with col2:
        st.color_picker('Water', '#87ceeb')
    with col3:
        st.color_picker('Road', '#cf3476')
    col4,col5,col6 = st.columns(3)
    with col4:
        st.color_picker('Land', '#a0522d')
    with col5:
        st.color_picker('Vegetation','#3cb371')
    with col6:
        st.color_picker('Unlabeled','#a9a9a9')

st.sidebar.markdown("""
### How to Use
1. Upload image **or** use Latitude/Longitude + Date
2. Wait for segmentation
3. View mask & class distribution
""")

# ---------------- COLORS ---------------- #
class_colors = {
    0: (25,25,112),
    1: (160,82,45),
    2: (207,52,118),
    3: (60,179,113),
    4: (135,206,235),
    5: (169,169,169)
}

class_names = {
    0: 'Building',
    1: 'Land',
    2: 'Road',
    3: 'Vegetation',
    4: 'Water',
    5: 'Unlabeled'
}

# ---------------- MODEL ---------------- #
def get_model(num_classes=6):
    model = deeplabv3_resnet50(pretrained=False)
    model.classifier[4] = nn.Conv2d(256, num_classes, 1)
    model.aux_classifier = None
    return model

def prepare_image(image):
    transform = A.Compose([
        A.Resize(256, 256),
        A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
        ToTensorV2()
    ])
    image_np = np.array(image)
    return transform(image=image_np)['image'].unsqueeze(0)

def colorize_mask(mask):
    color_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls, color in class_colors.items():
        color_mask[mask == cls] = color
    return color_mask

# ---------------- MAIN APP ---------------- #
def main():
    st.title("AI-Driven Satellite Image Segmentation")

    @st.cache_resource
    def load_model():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = get_model().to(device)
        state = torch.load("best_model.pth", map_location=device)
        state = {k:v for k,v in state.items() if "aux_classifier" not in k}
        model.load_state_dict(state, strict=False)
        model.eval()
        return model, device

    model, device = load_model()

    mode = st.radio("Input Mode", ["Upload Image", "Latitude / Longitude + Date"])
    image = None

    if mode == "Upload Image":
        uploaded_file = st.file_uploader("Upload satellite image", type=["jpg","png","jpeg"])
        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")

    else:
        col1, col2 = st.columns(2)
        with col1:
            lat = st.number_input("Latitude", value=17.3850)
        with col2:
            lon = st.number_input("Longitude", value=78.4867)
        # Show location on map
        location_df = pd.DataFrame({
            "lat": [lat],
            "lon": [lon]
        })

        st.map(location_df)
        selected_date = st.date_input("Select Date", value=date.today())

        area = st.selectbox("Area Size", [0.25, 1, 5, 10],
                            format_func=lambda x: f"{x} km × {x} km")

        if st.button("Fetch Satellite Image"):
            with st.spinner("Fetching satellite image..."):
                result = fetch_satellite_image(lat, lon, selected_date, area)

                if isinstance(result, str) and result == "FUTURE_DATE":
                    st.warning("🚫 Satellite data for this date is not available yet.")
                    return

                image = Image.fromarray(result)

    if image is None:
        return

    st.image(image, caption="Input Image", use_container_width=True)

    input_tensor = prepare_image(image).to(device)

    with torch.no_grad():
        output = model(input_tensor)['out']
        predictions = torch.argmax(output, dim=1).squeeze().cpu().numpy()

    color_mask = colorize_mask(predictions)

    image_np = np.array(image.resize((256,256)))
    overlay = (0.6*image_np + 0.4*color_mask).astype(np.uint8)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.image(image, caption="Original Image", use_container_width=True)

    with col2:
        st.image(color_mask, caption="Segmentation Mask", use_container_width=True)

    with col3:
        st.image(overlay, caption="Overlay Visualization", use_container_width=True)

# Class distribution chart
    unique, counts = np.unique(predictions, return_counts=True)
    percentages = counts / predictions.size * 100

    df = pd.DataFrame({
        "Class": [class_names[i] for i in unique],
        "Percentage": percentages
    })

    st.subheader("Class Distribution")
    st.bar_chart(df.set_index("Class"))

    urban = df[df["Class"].isin(["Vegetation","Land"])]["Percentage"].sum()
    st.success(f"🌱 Potential Urbanization Area: **{urban:.2f}%**")

    st.write("### Detailed Breakdown")
    for _, row in df.iterrows():
        st.info(f"{row['Class']}: {row['Percentage']:.2f}%")

if __name__ == "__main__":
    main()
