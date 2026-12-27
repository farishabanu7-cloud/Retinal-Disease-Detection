
import os
from datetime import datetime

import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
import pandas as pd

from torchvision import transforms
from PIL import Image, ImageOps


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="RetinaAI - Retinal Disease Detection",
    page_icon="👁️",
    layout="wide"
)


# --------------------------------------------------
# PROFESSIONAL RETINAAI DESIGN
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #0B1220 0%, #101C30 100%);
}

[data-testid="stHeader"] {
    background: rgba(11, 18, 32, 0.9);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101D32 0%, #091322 100%);
    border-right: 1px solid #263B52;
}

[data-testid="stSidebar"] * {
    color: #E5EEF7;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    background: #17283D;
    border-radius: 9px;
    padding: 10px;
    margin-bottom: 7px;
}

h1, h2, h3 {
    color: #F1F7FC !important;
    font-weight: 700 !important;
}

p, label, li {
    color: #C3D2E2;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #172A40, #1B354C);
    border: 1px solid #28516A;
    padding: 20px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: #2DD4BF;
}

[data-testid="stMetricLabel"] {
    color: #B8CADA;
}

.stButton > button {
    background: linear-gradient(90deg, #0D9488, #0EA5A4);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 22px;
    font-weight: 700;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #14B8A6;
    color: white;
    border: 1px solid #5EEAD4;
}

[data-testid="stFileUploader"] {
    background: #142438;
    border: 1px dashed #2DD4BF;
    border-radius: 12px;
    padding: 15px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #28516A;
    border-radius: 10px;
}

[data-testid="stAlert"] {
    border-radius: 10px;
}

hr {
    border-color: #29435A;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


PROJECT_FOLDER = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_FOLDER, "retinal_resnet18_final.pth")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# 2. LOAD TRAINED RESNET18 MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 4)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    class_names = checkpoint.get(
        "class_names",
        ["CNV", "DME", "DRUSEN", "NORMAL"]
    )

    return model, class_names


if not os.path.exists(MODEL_PATH):
    st.error("Trained model file not found. Please check the project folder.")
    st.stop()

try:
    model, class_names = load_model()
except Exception as error:
    st.error(f"Unable to load the trained model: {error}")
    st.stop()


# --------------------------------------------------
# 3. IMAGE PREPROCESSING
# --------------------------------------------------

image_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# 4. SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("👁️ RetinaAI")
st.sidebar.caption("Retinal Disease Detection System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "OCT Prediction",
        "Prediction History",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.write("**Model:** ResNet18")
st.sidebar.write("**Classes:** 4")
st.sidebar.write(f"**Device:** {device}")

st.sidebar.caption("Deep Learning | Medical Imaging")


# --------------------------------------------------
# 5. HOME DASHBOARD
# --------------------------------------------------

if page == "Home":

    st.title("👁️ RetinaAI Dashboard")

    st.subheader("AI-Powered Retinal Disease Detection")

    st.write(
        "An OCT image classification system using "
        "Deep Learning and the ResNet18 architecture."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Disease Categories", "4")
    col2.metric("Model Architecture", "ResNet18")
    col3.metric("Test Accuracy", "70.40%")

    st.divider()

    st.subheader("Supported Retinal Categories")

    col1, col2 = st.columns(2)

    with col1:
        st.info("**CNV**\n\nChoroidal Neovascularization")

        st.info("**DRUSEN**\n\nAccumulation of deposits beneath the retina")

    with col2:
        st.info("**DME**\n\nDiabetic Macular Edema")

        st.success("**NORMAL**\n\nNormal retinal OCT image")

    st.divider()

    st.subheader("Getting Started")

    st.write(
        "Select OCT Prediction from the sidebar to upload "
        "an OCT image and obtain a model prediction."
    )


# --------------------------------------------------
# 6. OCT IMAGE PREDICTION
# --------------------------------------------------

elif page == "OCT Prediction":

    st.title("🔬 OCT Image Prediction")

    st.write("Upload an OCT image to predict its retinal category.")

    uploaded_file = st.file_uploader(
        "Choose an OCT image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("Uploaded OCT Image")
            st.image(
                image,
                caption=uploaded_file.name,
                use_container_width=True
            )

        with col2:
            st.subheader("Image Information")
            st.write(f"**Filename:** {uploaded_file.name}")
            st.write(f"**Image size:** {image.size}")
            st.write(f"**Image mode:** {image.mode}")

        if st.button("Predict Retinal Disease", type="primary"):

            with st.spinner("Analysing OCT image..."):

                image_tensor = image_transforms(image)
                image_tensor = image_tensor.unsqueeze(0).to(device)

                with torch.no_grad():

                    outputs = model(image_tensor)

                    probabilities = torch.softmax(outputs, dim=1)

                    confidence, predicted_class = torch.max(
                        probabilities, dim=1
                    )

                predicted_label = class_names[predicted_class.item()]
                confidence_score = confidence.item() * 100

                probability_values = (
                    probabilities[0].cpu().numpy() * 100
                )

            st.divider()

            st.subheader("Prediction Result")

            result_col1, result_col2 = st.columns(2)

            with result_col1:
                st.success(f"Predicted Class: {predicted_label}")

            with result_col2:
                st.metric(
                    "Model Confidence Score",
                    f"{confidence_score:.2f}%"
                )

            st.subheader("Class-wise Prediction Scores")

            probability_df = pd.DataFrame(
                {"Score (%)": probability_values},
                index=class_names
            )

            st.bar_chart(probability_df)

            # Store prediction in session history
            if "prediction_history" not in st.session_state:
                st.session_state.prediction_history = []

            st.session_state.prediction_history.append({
                "Date and Time": datetime.now().strftime(
                    "%d-%m-%Y %H:%M:%S"
                ),
                "Image": uploaded_file.name,
                "Predicted Class": predicted_label,
                "Confidence (%)": round(confidence_score, 2)
            })

            st.warning(
                "Research prototype only. This model is not clinically "
                "validated and must not be used for medical diagnosis "
                "or treatment decisions."
            )


# --------------------------------------------------
# 7. PREDICTION HISTORY
# --------------------------------------------------

elif page == "Prediction History":

    st.title("📋 Prediction History")

    st.write("Review predictions made during this application session.")

    history = st.session_state.get("prediction_history", [])

    if history:

        history_df = pd.DataFrame(history)

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Prediction History",
            data=csv_data,
            file_name="retinaai_prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Prediction History"):
            st.session_state.prediction_history = []
            st.rerun()

    else:
        st.info("No predictions available yet. Visit OCT Prediction first.")


# --------------------------------------------------
# 8. MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.title("📊 Model Performance")

    st.write(
        "Evaluation results from the independent test dataset "
        "used in this project."
    )

    st.metric("Test Accuracy", "70.40%")

    performance_data = pd.DataFrame({
        "Class": ["CNV", "DME", "DRUSEN", "NORMAL"],
        "Precision": [0.73, 0.66, 0.73, 0.72],
        "Recall": [0.76, 0.86, 0.31, 0.89],
        "F1-score": [0.74, 0.75, 0.43, 0.79]
    })

    st.subheader("Classification Report")

    st.dataframe(
        performance_data,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Class-wise Performance Comparison")

    chart_data = performance_data.set_index("Class")[
        ["Precision", "Recall", "F1-score"]
    ]

    st.bar_chart(chart_data)

    st.info(
        "DRUSEN has lower recall than the other classes. "
        "This indicates that the model misses some DRUSEN samples."
    )

    st.caption(
        "These are recorded evaluation results, not live measurements."
    )


# --------------------------------------------------
# 9. ABOUT PROJECT
# --------------------------------------------------

elif page == "About Project":

    st.title("ℹ️ About the Project")

    st.subheader(
        "Retinal Disease Detection Using Deep Learning on OCT Images"
    )

    st.write(
        "This project uses deep learning to classify retinal "
        "Optical Coherence Tomography (OCT) images into four categories."
    )

    st.subheader("Technologies Used")

    technologies = [
        "Python",
        "PyTorch",
        "Torchvision",
        "ResNet18",
        "Convolutional Neural Networks",
        "Transfer Learning",
        "Streamlit",
        "Pandas",
        "Matplotlib"
    ]

    for technology in technologies:
        st.write("•", technology)

    st.subheader("Project Workflow")

    st.write("""
    1. OCT image dataset collection.
    2. Image preprocessing and resizing.
    3. ResNet18 model development.
    4. Model training and evaluation.
    5. Model saving and loading.
    6. Streamlit application development.
    7. OCT image prediction.
    """)

    st.subheader("Important Disclaimer")

    st.warning(
        "This application is an academic research prototype. "
        "It is not clinically validated and cannot replace "
        "professional ophthalmological examination."
    )


# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "RetinaAI | Retinal Disease Detection Using Deep Learning | "
    "Academic Research Project"
)
