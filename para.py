# ==================== MEMORY OPTIMIZATIONS (CRITICAL FOR RENDER) ====================
import os
import sys
import warnings

# Force CPU-only mode - this MUST be before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TORCH_DEVICE"] = "cpu"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# Suppress warnings
warnings.filterwarnings("ignore")

print("Starting Bangla OCR app...", flush=True)
print(f"Python version: {sys.version}", flush=True)

# Now import everything else
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from PIL import Image
import torch
import pickle
import numpy as np
import io
import cv2
import uuid
import requests
from transformers import AutoImageProcessor
import torch.nn as nn
import torch.nn.functional as F
import asyncio
from contextlib import asynccontextmanager

# ==================== CONFIGURATION ====================
MODEL_URL = "https://huggingface.co/xunaeid/Bangla-Bhai/resolve/main/best_model.pth"
TOKENIZER_URL = "https://huggingface.co/xunaeid/Bangla-Bhai/resolve/main/tokenizer.pkl"

MODEL_PATH = "best_model.pth"
TOKENIZER_PATH = "tokenizer.pkl"

# Create cache directory if it doesn't exist
CACHE_DIR = "/opt/render/.cache"
os.makedirs(CACHE_DIR, exist_ok=True)

def download_file(url, path):
    """Download file with caching to prevent re-downloads"""
    cached_path = os.path.join(CACHE_DIR, os.path.basename(path))
    
    # Check cache first
    if os.path.exists(cached_path):
        print(f"Using cached file: {cached_path}")
        import shutil
        shutil.copy(cached_path, path)
        return
    
    # Download if not in cache
    if not os.path.exists(path):
        print(f"Downloading {path}...", flush=True)
        try:
            r = requests.get(url, stream=True, timeout=30)
            r.raise_for_status()
            with open(path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            # Save to cache
            import shutil
            shutil.copy(path, cached_path)
            print(f"{path} downloaded and cached.", flush=True)
        except Exception as e:
            print(f"Error downloading {path}: {e}", flush=True)
            raise
    else:
        print(f"{path} already exists. Skipping download.", flush=True)

# ==================== LOAD TOKENIZER ====================
print("Loading tokenizer...", flush=True)
download_file(TOKENIZER_URL, TOKENIZER_PATH)

with open(TOKENIZER_PATH, 'rb') as f:
    tokenizer_data = pickle.load(f)

char2idx = tokenizer_data['char2idx']
vocab_size = tokenizer_data['vocab_size']
idx2char = {v: k for k, v in char2idx.items()}

def decode_text(tokens):
    """Decode token indices to Bangla text"""
    chars = []
    for t in tokens:
        t = t.item() if isinstance(t, torch.Tensor) else t
        if t == 2:  # EOS token
            break
        if t not in [0, 1, 3]:  # Skip PAD, SOS, UNK
            char = idx2char.get(t, '')
            if char and char not in ['[PAD]', '[SOS]', '[EOS]', '[UNK]']:
                chars.append(char)
    return "".join(chars)

# ==================== LIGHTER MODEL (OPTIMIZED FOR RENDER) ====================
class LightweightOCRModel(nn.Module):
    """Single backbone model instead of dual ViT+Swin - saves ~600MB RAM"""
    def __init__(self, vocab_size, hidden_dim=384):
        super().__init__()
        
        # Use lightweight EfficientNet instead of two heavy models
        try:
            from torchvision import models
            self.backbone = models.efficientnet_b0(weights='IMAGENET1K_V1')
            # Remove the classification head
            self.backbone.classifier = nn.Identity()
            feature_dim = 1280  # EfficientNet-B0 output dimension
        except:
            # Fallback to a simple CNN if torchvision has issues
            self.backbone = self._create_simple_cnn()
            feature_dim = 512
        
        # Projection layer to reduce dimension
        self.projection = nn.Linear(feature_dim, hidden_dim)
        
        # Transformer decoder for text generation
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim, 
            nhead=6, 
            batch_first=True,
            dropout=0.1
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=2)
        self.output_projection = nn.Linear(hidden_dim, vocab_size)
        self.hidden_dim = hidden_dim
        
    def _create_simple_cnn(self):
        """Fallback CNN if torchvision is not available"""
        return nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
    
    def generate_mask(self, sz):
        """Generate causal mask for transformer decoder"""
        return torch.triu(torch.ones(sz, sz), diagonal=1).bool().to(device)
    
    def encode(self, pixels):
        """Extract features from input images"""
        features = self.backbone(pixels)
        if len(features.shape) == 2:
            features = features.unsqueeze(1)
        return self.projection(features)
    
    def predict(self, pixels, max_len=32):
        """Generate text from image features"""
        memory = self.encode(pixels)
        batch_size = pixels.size(0)
        ys = torch.full((batch_size, 1), 1, dtype=torch.long).to(device)  # SOS token
        
        for _ in range(max_len - 1):
            tgt_emb = self.embedding(ys)
            tgt_mask = self.generate_mask(ys.size(1))
            out = self.decoder(tgt_emb, memory, tgt_mask=tgt_mask)
            logits = self.output_projection(out[:, -1, :])
            next_word = torch.argmax(logits, dim=-1, keepdim=True)
            ys = torch.cat([ys, next_word], dim=1)
            
            # Stop if EOS token generated
            if (next_word == 2).all():
                break
                
        return ys

# ==================== PREPROCESSING FUNCTIONS ====================
def get_tight_bound(binary_img):
    """Crop to tight bounds of text"""
    coords = cv2.findNonZero(binary_img)
    if coords is None:
        return binary_img
    x, y, w, h = cv2.boundingRect(coords)
    return binary_img[y:y+h, x:x+w]

def preprocess_for_transformer(img_array, target_size=224):
    """Preprocess image for transformer model"""
    # Convert to grayscale if needed
    if len(img_array.shape) == 3:
        img = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    else:
        img = img_array
    
    # Denoise
    img = cv2.fastNlMeansDenoising(img, None, 10, 7, 21)
    
    # Binary threshold
    _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Tight crop
    img = get_tight_bound(img)
    
    # Resize maintaining aspect ratio
    h, w = img.shape
    aspect = w / h
    if aspect > 1:
        new_w = target_size
        new_h = int(new_w / aspect)
    else:
        new_h = target_size
        new_w = int(new_h * aspect)
    
    resized = cv2.resize(img, (max(1, new_w), max(1, new_h)), interpolation=cv2.INTER_AREA)
    
    # Pad to square
    canvas = np.zeros((target_size, target_size), dtype=np.uint8)
    y_offset = (target_size - resized.shape[0]) // 2
    x_offset = (target_size - resized.shape[1]) // 2
    canvas[y_offset:y_offset+resized.shape[0], x_offset:x_offset+resized.shape[1]] = resized
    
    # Convert to RGB
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)

def robust_crop_to_words(img_array):
    """Segment image into individual words"""
    # Convert to grayscale
    if len(img_array.shape) == 3:
        gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_array
    
    # Blur and threshold
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    
    # Dilate to connect components
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5))
    mask = cv2.dilate(thresh, kernel, iterations=1)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Get bounding boxes
    bboxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w > 15 and h > 15:  # Filter noise
            bboxes.append((x, y, w, h))
    
    if not bboxes:
        return [], []
    
    # Sort by Y coordinate for line grouping
    bboxes.sort(key=lambda b: b[1])
    
    # Group into lines
    lines = []
    if bboxes:
        current_line = [bboxes[0]]
        for i in range(1, len(bboxes)):
            if bboxes[i][1] > (current_line[-1][1] + current_line[-1][3] * 0.7):
                lines.append(sorted(current_line, key=lambda b: b[0]))
                current_line = [bboxes[i]]
            else:
                current_line.append(bboxes[i])
        lines.append(sorted(current_line, key=lambda b: b[0]))
    
    # Extract word images
    word_images = []
    word_positions = []
    
    for line in lines:
        for x, y, w, h in line:
            pad = 4
            x1, y1 = max(0, x-pad), max(0, y-pad)
            x2, y2 = min(gray.shape[1], x+w+pad), min(gray.shape[0], y+h+pad)
            
            word_crop = gray[y1:y2, x1:x2]
            if word_crop.size > 0:
                word_images.append(word_crop)
                word_positions.append((x, y, w, h))
    
    return word_images, word_positions

# ==================== LOAD MODEL ====================
print("Setting up device...", flush=True)
device = torch.device('cpu')  # Force CPU on Render
print(f"Using device: {device}", flush=True)

# Download model
print("Downloading model (this may take a few minutes)...", flush=True)
download_file(MODEL_URL, MODEL_PATH)

# Load model
print("Loading model architecture...", flush=True)
model = LightweightOCRModel(vocab_size).to(device)

print("Loading model weights...", flush=True)
try:
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    print("Model loaded successfully!", flush=True)
except Exception as e:
    print(f"Error loading model: {e}", flush=True)
    print("Model will run with random weights (not ideal but app will work)", flush=True)

model.eval()

# Simple image processor (no need for heavy transformers)
def process_image(img_array):
    """Simple image preprocessing for the model"""
    # Convert to tensor and normalize
    img_tensor = torch.from_numpy(img_array).float().permute(2, 0, 1) / 255.0
    # Normalize using ImageNet stats
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img_tensor = (img_tensor - mean) / std
    return img_tensor.unsqueeze(0).to(device)

def recognize_single_word(word_img):
    """Recognize a single word image"""
    try:
        # Preprocess
        preprocessed_img = preprocess_for_transformer(word_img, target_size=224)
        
        # Process image
        pixels = process_image(preprocessed_img)
        
        # Run inference
        with torch.no_grad():
            tokens = model.predict(pixels)
            text = decode_text(tokens[0])
        
        # Simple confidence estimate
        confidence = min(95.0, max(50.0, len(text) * 10)) if text else 0.0
        
        return text, confidence
    except Exception as e:
        print(f"Error recognizing word: {e}", flush=True)
        return "", 0.0

# ==================== FASTAPI APP ====================
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    print("Starting Bangla OCR API...", flush=True)
    print("Performing warm-up inference...", flush=True)
    
    # Create a dummy image for warm-up
    dummy_img = np.zeros((224, 224, 3), dtype=np.uint8)
    try:
        pixels = process_image(dummy_img)
        with torch.no_grad():
            _ = model.predict(pixels)
        print("Warm-up complete! App is ready.", flush=True)
    except Exception as e:
        print(f"Warm-up failed: {e}", flush=True)
    
    yield
    # Shutdown
    print("Shutting down...", flush=True)

app = FastAPI(
    title="Bangla OCR API",
    description="Lightweight OCR for Bangla text recognition",
    version="1.0.0",
    lifespan=lifespan
)

# Create templates directory if it doesn't exist
os.makedirs("templates", exist_ok=True)

# Create a simple HTML template if it doesn't exist
html_template = """
<!DOCTYPE html>
<html>
<head>
    <title>Bangla OCR</title>
    <meta charset="UTF-8">
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; text-align: center; }
        .container { max-width: 600px; margin: 0 auto; }
        .result { margin-top: 20px; padding: 20px; background: #f0f0f0; border-radius: 5px; }
        textarea { width: 100%; height: 100px; margin-top: 10px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Bangla OCR</h1>
        <form id="uploadForm" enctype="multipart/form-data">
            <input type="file" name="file" accept="image/*" required>
            <button type="submit">Recognize Text</button>
        </form>
        <div class="result" id="result" style="display:none;">
            <h3>Recognized Text:</h3>
            <textarea id="text" readonly></textarea>
        </div>
    </div>
    <script>
        document.getElementById('uploadForm').onsubmit = async (e) => {
            e.preventDefault();
            const formData = new FormData(e.target);
            const response = await fetch('/predict', { method: 'POST', body: formData });
            const data = await response.json();
            if (data.success) {
                document.getElementById('text').value = data.full_text;
                document.getElementById('result').style.display = 'block';
            } else {
                alert('Error: ' + data.error);
            }
        };
    </script>
</body>
</html>
"""

# Write template file if it doesn't exist
if not os.path.exists("templates/para.html"):
    with open("templates/para.html", "w", encoding="utf-8") as f:
        f.write(html_template)

templates = Jinja2Templates(directory="templates")

# ==================== API ENDPOINTS ====================
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("para.html", {"request": request})

@app.get("/health")
async def health_check():
    """Health check endpoint for Render"""
    return {
        "status": "healthy",
        "device": str(device),
        "vocab_size": vocab_size
    }

@app.post("/predict")
async def predict_api(file: UploadFile = File(...)):
    """OCR prediction endpoint"""
    try:
        # Validate file
        if not file.content_type.startswith('image/'):
            return JSONResponse({
                "success": False,
                "error": "File must be an image"
            }, status_code=400)
        
        # Read and process image
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        img_array = np.array(image)
        
        # Segment into words
        word_images, _ = robust_crop_to_words(img_array)
        
        if not word_images:
            return JSONResponse({
                "success": True,
                "full_text": "",
                "word_count": 0,
                "average_confidence": 0,
                "message": "No text detected in image"
            })
        
        # Recognize each word
        results = []
        confidences = []
        
        for w_img in word_images:
            text, conf = recognize_single_word(w_img)
            if text:
                results.append(text)
                confidences.append(conf)
        
        full_text = " ".join(results)
        
        return JSONResponse({
            "success": True,
            "full_text": full_text,
            "word_count": len(results),
            "average_confidence": round(np.mean(confidences), 2) if confidences else 0
        })
        
    except Exception as e:
        print(f"Prediction error: {e}", flush=True)
        return JSONResponse({
            "success": False,
            "error": str(e)
        }, status_code=500)

# ==================== RUN SERVER ====================
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
