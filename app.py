import streamlit as st
import torch
import torch.nn as nn
import timm
import pickle
import numpy as np
import cv2
import librosa
from PIL import Image
from torchvision import transforms
import re

st.set_page_config(page_title="DeepShield", layout="wide")

# ================= IMAGE MODEL =================
image_model = timm.create_model('efficientnet_b0', pretrained=False)
image_model.classifier = nn.Linear(image_model.classifier.in_features, 2)
image_model.load_state_dict(torch.load("image_model_mtcnn.pth", map_location="cpu"))
image_model.eval()

# ================= VIDEO MODEL =================
class CNN_LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = timm.create_model('efficientnet_b0', pretrained=False)
        self.cnn.classifier = nn.Identity()
        self.lstm = nn.LSTM(1280, 256, batch_first=True)
        self.fc = nn.Linear(256, 2)

    def forward(self, x):
        B,T,C,H,W = x.shape
        x = x.view(B*T, C, H, W)
        x = self.cnn(x)
        x = x.view(B,T,-1)
        x,_ = self.lstm(x)
        x = x[:,-1,:]
        return self.fc(x)

video_model = CNN_LSTM()
video_model.load_state_dict(torch.load("video_model.pth", map_location="cpu"))
video_model.eval()

# ================= AUDIO MODEL =================
class AudioCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1,16,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(64*16*16,128), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128,2)
        )

    def forward(self,x):
        x = self.conv(x)
        x = x.view(x.size(0),-1)
        return self.fc(x)

audio_model = AudioCNN()
audio_model.load_state_dict(torch.load("audio_model.pth", map_location="cpu"))
audio_model.eval()

# ================= TEXT + JOB =================
text_model = pickle.load(open("text_model.pkl","rb"))
vectorizer = pickle.load(open("vectorizer.pkl","rb"))

job_model = pickle.load(open("job_model.pkl","rb"))
job_vectorizer = pickle.load(open("job_vectorizer.pkl","rb"))

# ================= TRANSFORMS =================
img_transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor()
])

# ================= VIDEO FUNCTION =================
def extract_frames(video_path, num_frames=16):
    cap = cv2.VideoCapture(video_path)
    frames = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(total//num_frames,1)

    for i in range(0,total,step):
        cap.set(cv2.CAP_PROP_POS_FRAMES,i)
        ret,frame = cap.read()
        if not ret: break
        frame = cv2.resize(frame,(128,128))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = frame/255.0
        frames.append(frame)
        if len(frames)==num_frames: break

    cap.release()
    frames = torch.tensor(np.array(frames)).permute(0,3,1,2).float()
    return frames.unsqueeze(0)

# ================= AUDIO FUNCTION =================
def extract_audio_features(file):
    y, sr = librosa.load(file, duration=3)
    mel = librosa.feature.melspectrogram(y=y, sr=sr)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = np.resize(mel_db, (128,128))
    return torch.tensor(mel_db.tolist()).unsqueeze(0).unsqueeze(0).float()

# ================= JOB FUNCTIONS =================
def extract_details(text):
    email = re.findall(r'\S+@\S+', text)
    website = re.findall(r'www\.\S+', text)
    return {
        "company": text.split()[0],
        "email": email[0] if email else "Not Found",
        "website": website[0] if website else "Not Found"
    }

def detect_type(text):
    if any(k in text.lower() for k in ["intern","internship","trainee"]):
        return "Internship"
    return "Job"

def rule_check(text):
    if "fee" in text.lower() or "pay" in text.lower():
        return "Suspicious"
    return "Normal"

# ================= UI =================
st.title("🛡️ DeepShield Detection System")

option = st.sidebar.selectbox("Select Module",[
    "Image Detection","Video Detection","Audio Detection",
    "Text Detection","Job Scam Detection"
])

# ================= IMAGE =================
if option=="Image Detection":
    file = st.file_uploader("Upload Image", type=["jpg","png"])
    if file:
        img = Image.open(file).convert("RGB")
        st.image(img, width=300)

        x = img_transform(img).unsqueeze(0)
        with torch.no_grad():
            out = image_model(x)
            prob = torch.softmax(out,1)
            pred = torch.argmax(prob,1).item()

        if pred == 0:
            st.success("Real")
        else:
            st.error("Fake")

        st.write("Confidence:",round(prob.max().item()*100,2),"%")

# ================= VIDEO =================
elif option=="Video Detection":
    file = st.file_uploader("Upload Video", type=["mp4"])
    if file:
        open("temp.mp4","wb").write(file.read())
        st.video("temp.mp4")

        x = extract_frames("temp.mp4")
        with torch.no_grad():
            out = video_model(x)
            prob = torch.softmax(out,1)
            pred = torch.argmax(prob,1).item()

        if pred == 0:
            st.success("Real")
        else:
            st.error("Fake")

        st.write("Confidence:",round(prob.max().item()*100,2),"%")

# ================= AUDIO =================
elif option=="Audio Detection":
    file = st.file_uploader("Upload Audio", type=["wav"])
    if file:
        open("temp.wav","wb").write(file.read())
        st.audio("temp.wav")

        x = extract_audio_features("temp.wav")
        with torch.no_grad():
            out = audio_model(x)
            prob = torch.softmax(out,1)
            pred = torch.argmax(prob,1).item()

        if pred == 0:
            st.success("Real")
        else:
            st.error("Fake")

        st.write("Confidence:",round(prob.max().item()*100,2),"%")

# ================= TEXT =================
elif option=="Text Detection":
    text = st.text_area("Enter text")
    if st.button("Analyze"):
        vec = vectorizer.transform([text])
        pred = text_model.predict(vec)[0]
        prob = text_model.predict_proba(vec)[0].max()

        if pred == 0:
            st.success("Real")
        else:
            st.error("Fake")

        st.write("Confidence:",round(prob*100,2),"%")

# ================= JOB =================
elif option=="Job Scam Detection":
    text = st.text_area("Paste Job Description")
    if st.button("Check"):
        vec = job_vectorizer.transform([text])
        pred = job_model.predict(vec)[0]
        prob = job_model.predict_proba(vec)[0].max()

        details = extract_details(text)
        job_type = detect_type(text)
        rule = rule_check(text)

        result = "Scam" if pred==1 or rule=="Suspicious" else "Safe"

        st.write("Type:",job_type)
        st.write("Company:",details['company'])
        st.write("Email:",details['email'])
        st.write("Website:",details['website'])

        if result == "Scam":
            st.error("Scam")
        else:
            st.success("Safe")

        st.write("Confidence:",round(prob*100,2),"%")
        
        