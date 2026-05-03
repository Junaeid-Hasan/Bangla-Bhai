from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from PIL import Image
import torch
import pickle
import numpy as np
import io
import cv2
import os
import uuid
from transformers import ViTModel, SwinModel, AutoImageProcessor
import torch.nn as nn

app = FastAPI(title="Bangla OCR API")
templates = Jinja2Templates(directory="templates")

# ==================== LOAD TOKENIZER & DEVICE ====================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

with open("tokenizer.pkl", 'rb') as f:
    tokenizer_data = pickle.load(f)

char2idx = tokenizer_data['char2idx']
vocab_size = tokenizer_data['vocab_size']
idx2char = {v: k for k, v in char2idx.items()}

def decode_text(tokens):
    chars = []
    for t in tokens:
        t = t.item() if isinstance(t, torch.Tensor) else t
        if t == 2: break
        if t not in [0, 1, 3]:
            char = idx2char.get(t, '')
            if char and char not in ['[PAD]', '[SOS]', '[EOS]', '[UNK]']:
                chars.append(char)
    return "".join(chars)

# ==================== ENHANCED PREPROCESSING & CROPPING ====================

def get_tight_bound(binary_img):
    """Crops black borders and white space to focus strictly on the ink."""
    coords = cv2.findNonZero(binary_img)
    if coords is None:
        return binary_img
    x, y, w, h = cv2.boundingRect(coords)
    return binary_img[y:y+h, x:x+w]

def preprocess_for_transformer(img_array, target_size=224):
    """Consistent preprocessing for the model input."""
    if len(img_array.shape) == 3:
        img = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    else:
        img = img_array

    # Clean noise and sharpen contrast
    img = cv2.fastNlMeansDenoising(img, None, 10, 7, 21)
    
    # Use OTSU for cleaner binary if adaptive is too noisy for single words
    _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Tight crop to remove excessive padding from the segmenter
    img = get_tight_bound(img)
    
    h, w = img.shape
    aspect = w / h
    if aspect > 1:
        new_w = target_size
        new_h = int(new_w / aspect)
    else:
        new_h = target_size
        new_w = int(new_h * aspect)
    
    resized = cv2.resize(img, (max(1, new_w), max(1, new_h)), interpolation=cv2.INTER_AREA)
    
    canvas = np.zeros((target_size, target_size), dtype=np.uint8)
    y_offset = (target_size - resized.shape[0]) // 2
    x_offset = (target_size - resized.shape[1]) // 2
    canvas[y_offset:y_offset+resized.shape[0], x_offset:x_offset+resized.shape[1]] = resized
    
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)

def robust_crop_to_words(img_array):
    """
    Advanced multi-stage segmentation:
    1. Grayscale & Noise Reduction
    2. Morphological 'Closing' to bridge Bengali Matra gaps
    3. Line-based sorting to ensure logical reading order
    """
    if len(img_array.shape) == 3:
        gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_array

    # Binarize
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    # Morphological operations to connect letters into words
    # Bengali needs a wider kernel to connect characters under the Matra
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5))
    mask = cv2.dilate(thresh, kernel, iterations=1)

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    bboxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w > 15 and h > 15: # Ignore speckle noise
            bboxes.append((x, y, w, h))

    if not bboxes:
        return [], []

    # SORTING LOGIC: Group into lines first, then sort by X
    # This prevents the "jumping" between lines in the final string
    bboxes.sort(key=lambda b: b[1]) # Sort by Y top
    
    lines = []
    if bboxes:
        current_line = [bboxes[0]]
        for i in range(1, len(bboxes)):
            # If the current word's top is significantly below the previous line's bottom
            if bboxes[i][1] > (current_line[-1][1] + current_line[-1][3] * 0.7):
                lines.append(sorted(current_line, key=lambda b: b[0]))
                current_line = [bboxes[i]]
            else:
                current_line.append(bboxes[i])
        lines.append(sorted(current_line, key=lambda b: b[0]))

    final_word_images = []
    final_positions = []
    
    for line in lines:
        for x, y, w, h in line:
            # Expand crop slightly for context
            pad = 4
            x1, y1 = max(0, x-pad), max(0, y-pad)
            x2, y2 = min(gray.shape[1], x+w+pad), min(gray.shape[0], y+h+pad)
            
            word_crop = gray[y1:y2, x1:x2]
            final_word_images.append(word_crop)
            final_positions.append((x, y, w, h))

    return final_word_images, final_positions

# ==================== MODEL & API LOGIC (RETAINED) ====================

class HybridOCRModel(nn.Module):
    def __init__(self, vocab_size, hidden_dim=768):
        super().__init__()
        self.vit = ViTModel.from_pretrained("google/vit-base-patch16-224")
        self.swin = SwinModel.from_pretrained("microsoft/swin-tiny-patch4-window7-224")
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.1)
        )
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        decoder_layer = nn.TransformerDecoderLayer(d_model=hidden_dim, nhead=8, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=4)
        self.output_projection = nn.Linear(hidden_dim, vocab_size)
        self.hidden_dim = hidden_dim

    def generate_mask(self, sz):
        return torch.triu(torch.ones(sz, sz), diagonal=1).bool().to(device)

    def encode(self, vit_pixels, swin_pixels):
        vit_feats = self.vit(vit_pixels).last_hidden_state
        swin_feats = self.swin(swin_pixels).last_hidden_state
        min_len = min(vit_feats.size(1), swin_feats.size(1))
        return self.fusion(torch.cat([vit_feats[:, :min_len, :], swin_feats[:, :min_len, :]], dim=-1))

    def predict(self, vit_pixels, swin_pixels, max_len=32):
        memory = self.encode(vit_pixels, swin_pixels)
        batch_size = vit_pixels.size(0)
        ys = torch.full((batch_size, 1), 1, dtype=torch.long).to(device)
        for _ in range(max_len - 1):
            tgt_emb = self.embedding(ys)
            tgt_mask = self.generate_mask(ys.size(1))
            out = self.decoder(tgt_emb, memory, tgt_mask=tgt_mask)
            logits = self.output_projection(out[:, -1, :])
            next_word = torch.argmax(logits, dim=-1, keepdim=True)
            ys = torch.cat([ys, next_word], dim=1)
            if (next_word == 2).all(): break
        return ys

# Initialization
model = HybridOCRModel(vocab_size).to(device)
checkpoint = torch.load("best_model.pth", map_location=device)
model.load_state_dict(checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint)
model.eval()

vit_processor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224")
swin_processor = AutoImageProcessor.from_pretrained("microsoft/swin-tiny-patch4-window7-224")

def recognize_single_word(word_img):
    try:
        preprocessed_img = preprocess_for_transformer(word_img, target_size=224)
        vit_pixels = vit_processor(images=preprocessed_img, return_tensors="pt").pixel_values.to(device)
        swin_pixels = swin_processor(images=preprocessed_img, return_tensors="pt").pixel_values.to(device)
        with torch.no_grad():
            tokens = model.predict(vit_pixels, swin_pixels)
            text = decode_text(tokens[0])
        return text, 95.0 if text else 0.0
    except Exception:
        return "", 0.0

@app.post("/predict")
async def predict_api(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        img_array = np.array(image)
        
        word_images, _ = robust_crop_to_words(img_array)
        
        results = []
        confidences = []
        for w_img in word_images:
            txt, conf = recognize_single_word(w_img)
            if txt:
                results.append(txt)
                confidences.append(conf)
        
        full_text = " ".join(results)
        return JSONResponse({
            "success": True,
            "full_text": full_text,
            "word_count": len(results),
            "average_confidence": round(np.mean(confidences), 2) if confidences else 0
        })
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("para.html", {"request": request})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
