import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(3,32,3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32,64,3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64,128,3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),
            nn.Linear(128*26*26,256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256,2)
        )

    def forward(self,x):
        return self.net(x)

@st.cache_resource
def load_model():
    device = torch.device("cpu")
    model = SimpleCNN()
    model.load_state_dict(torch.load("best_fraud_model.pt", map_location=device))
    model.eval()
    return model

model = load_model()


transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

class_names = ["Non-Fraud", "Fraud"]

st.set_page_config(page_title="Insurance Fraud Detection", layout="centered")

st.title("🚗 Insurance Claim Fraud Detection")
st.write("Upload a car damage image to predict fraud likelihood.")

uploaded = st.file_uploader("Upload Image", type=["jpg","png","jpeg"])

if uploaded:

    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    img = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img)
        probs = torch.softmax(outputs, dim=1)[0].numpy()

    pred_idx = int(np.argmax(probs))
    pred_class = class_names[pred_idx]
    confidence = probs[pred_idx] * 100

    st.subheader(f"Prediction: **{pred_class}**")
    st.write(f"Confidence: **{confidence:.2f}%**")

    st.progress(int(confidence))

    st.markdown(
        f"""
        ### Probabilities
        - Non-Fraud: {probs[0]*100:.2f}%
        - Fraud: {probs[1]*100:.2f}%
        """
    )
