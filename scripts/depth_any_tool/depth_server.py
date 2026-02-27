import base64
import io
import numpy as np
import torch
from typing import Any, Dict
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

import sys
import os

# 1. Get the path to the folder you cloned
# This assumes depth_server.py is sitting next to the 'depth_anything_v2' folder
current_dir = os.path.dirname(os.path.abspath(__file__))
repo_path = os.path.join(current_dir, "depth_anything_v2")

# 2. Add THAT folder to the search path
sys.path.append(repo_path)

from depth_anything_v2.dpt import DepthAnythingV2

MODEL_NAME = "depth-anything-v2-small"

app = FastAPI(title="Depth Anything V2 Server", version="0.1")

# Load model once at startup
# DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
if torch.cuda.is_available():
    DEVICE = 'cuda'
elif torch.backends.mps.is_available():
    DEVICE = 'mps'
else:
    DEVICE = 'cpu'

# Using 'vits' (Small) 
model_configs = {'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]}}
model = DepthAnythingV2(**model_configs['vits'])
# Note: Ensure you have the .pth file in a 'checkpoints' folder

# ********************************************************************************************************************************************************
# IMPORTANT: Make sure you create a directory called checkpoints and add the file depth_anything_v2_vits.pth to it
# The checkpoints directory should be in the scripts/depth_any_tool folder.
# The .pth file can be downloaded here (Depth-Anything-V2-Small): https://github.com/DepthAnything/Depth-Anything-V2?tab=readme-ov-file#pre-trained-models
# AND clone the Depth Anything V2 repo and rename as 'depth_anything_v2'
# ********************************************************************************************************************************************************

model.load_state_dict(torch.load('checkpoints/depth_anything_v2_vits.pth', map_location='cpu'))

# added float()
model = model.to(DEVICE).float() # Move to device & force Float32 numbers
model.device = DEVICE           # Force-overwrite the internal dpt.py variable
model.eval()

def _pil_from_upload(upload: UploadFile) -> Image.Image:
    data = upload.file.read()
    if not data:
        raise ValueError("Empty image upload.")
    img = Image.open(io.BytesIO(data)).convert("RGB")
    return img

def _depth_to_png_base64(depth_np: np.ndarray) -> str:
    """
    Convert a depth map array to a grayscale PNG and base64-encode it.
    """
    # Normalize to 0-255 for visualization
    depth_norm = (depth_np - depth_np.min()) / (depth_np.max() - depth_np.min()) * 255.0
    depth_uint8 = depth_norm.astype(np.uint8)
    
    pil = Image.fromarray(depth_uint8, mode="L")
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL_NAME}

@app.post("/v1/depth")
async def get_depth(image: UploadFile = File(...)):
    try:
        # 1. Prepare Image
        pil_img = _pil_from_upload(image)
        cv_img = np.array(pil_img)[:, :, ::-1] # Convert RGB to BGR for the model

        # 2. Inference
        with torch.no_grad():
            depth = model.infer_image(cv_img)

        # 3. Create Base64 Visualization
        depth_png_b64 = _depth_to_png_base64(depth)

        # 4. Standardized Response
        resp: Dict[str, Any] = {
            "model": MODEL_NAME,
            "shape": list(depth.shape),
            "depth_map_b64": depth_png_b64,
            "min_val": float(depth.min()),
            "max_val": float(depth.max())
        }
        return JSONResponse(content=resp)

    except Exception as e:
        return JSONResponse(
            status_code=400,
            content={"model": MODEL_NAME, "error": str(e)}
        )
