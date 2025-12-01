from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory
import os
import uuid
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from facenet_pytorch import MTCNN
import cv2
import numpy as np

# Config
UPLOAD_DIR = os.path.join("static", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

SEQUENCE_LENGTH = 20          
INPUT_DIM = 2048
LABELS = {0: "Real", 1: "Fake"} 

# BiLSTM classifier 
class DeepfakeDetector(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, hidden_dim=256):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim,
                            num_layers=1, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, 2) # Outputs 2 logits

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        lstm_mean = lstm_out.mean(dim=1)  # (B, 2*hidden_dim)
        logits = self.fc(lstm_mean)       # (B, 2)
        return logits

def load_models(device):
    # Face detector
    mtcnn = MTCNN(
        image_size=224,
        margin=0,
        min_face_size=20,
        post_process=True,
        device=device
    )
    # CNN feature extractor 
    cnn = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True)
    cnn.fc = nn.Identity()
    cnn = cnn.eval().to(device)

    # Sequence classifier
    clf = DeepfakeDetector().to(device)
    weights_path = os.path.join("models", "bilstm_deepfake_detector.pth")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Model weights not found at {weights_path}")
    clf.load_state_dict(torch.load(weights_path, map_location=device))
    clf.eval()
    return mtcnn, cnn, clf

# Image transform for CNN
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((224, 224))
])

def extract_face_crops(video_path, mtcnn, max_frames=2000):
    """Return list of face RGB np.ndarrays [H,W,3] detected from frames."""
    cap = cv2.VideoCapture(video_path)
    faces = []
    total = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        total += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face = mtcnn(rgb, return_prob=False)
        if face is not None:
            faces.append(face.permute(1,2,0).cpu().numpy().astype("float32"))
            if len(faces) >= SEQUENCE_LENGTH:
                break
        if total >= max_frames:
            break
    cap.release()
    return faces

def frames_to_features(frames, device, cnn):
    """frames: list of RGB HxWx3 float32 arrays -> (T, 2048) numpy"""
    with torch.no_grad():
        tensor_frames = torch.stack([transform(f) for f in frames]).to(device)
        feats = cnn(tensor_frames)
        return feats.detach().cpu().numpy()

def predict_sequence(features, device, clf):
    """
    features: (T,2048) numpy
    returns (probs_array, error_message)
    """
    T = features.shape[0]
    if T < SEQUENCE_LENGTH:
        return None, f"Only {T} faces detected. Need at least {SEQUENCE_LENGTH}."
        
    seq = torch.tensor(features[:SEQUENCE_LENGTH], dtype=torch.float32).unsqueeze(0).to(device)
    
    with torch.no_grad():
        logits = clf(seq)
        probs = torch.softmax(logits, dim=1).cpu().numpy().squeeze()
    
    return probs, None

# MODIFIED FUNCTION 
def allowed_file(name):
    return "." in name and name.rsplit(".",1)[-1].lower() in {"mp4"}

# Flask app
app = Flask(__name__)
app.secret_key = "a-very-secret-key-you-should-change"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
mtcnn, cnn, clf = load_models(device)
print("Models loaded successfully.")

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files.get("video")
        if not file or file.filename == "":
            flash("Please select a video file.", "warning")
            return redirect(url_for("index"))

        # MODIFIED VALIDATION 
        if not allowed_file(file.filename):
            flash("Unsupported file type. Please upload .mp4 videos only.", "danger")
            return redirect(url_for("index"))

        fname = f"{uuid.uuid4().hex}_{file.filename}"
        save_path = os.path.join(UPLOAD_DIR, fname)
        file.save(save_path)

        # Pipeline: extract faces -> features -> classify
        try:
            faces = extract_face_crops(save_path, mtcnn)
            if len(faces) < SEQUENCE_LENGTH:
                flash(f"Detected only {len(faces)} faces. Need at least {SEQUENCE_LENGTH}. Try a longer/clearer clip.", "warning")
                return render_template("index.html", uploaded=fname, result=None, error=True)

            features = frames_to_features(faces, device, cnn)
            probs, err = predict_sequence(features, device, clf)

            if err:
                flash(err, "warning")
                return render_template("index.html", uploaded=fname, result=None, error=True)

            label_idx = int(np.argmax(probs))
            label = LABELS[label_idx]
            confidence_pct = round(float(probs[label_idx]) * 100, 2)
            
            real_pct = round(float(probs[0]) * 100, 2)
            fake_pct = round(float(probs[1]) * 100, 2)
            
            result_data = {
                "label": label,
                "confidence": confidence_pct,
                "real_percent": real_pct,
                "fake_percent": fake_pct
            }
            return render_template("index.html", uploaded=fname, result=result_data, error=False)

        except Exception as e:
            print(f"Error during processing: {e}")
            flash(f"An error occurred while processing the video. It may be corrupt or in an unsupported format. Error: {e}", "danger")
            return render_template("index.html", uploaded=fname, result=None, error=True)

    return render_template("index.html", uploaded=None, result=None, error=False)

@app.route("/static/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)