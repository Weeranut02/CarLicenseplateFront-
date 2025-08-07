from flask import Flask, render_template, request
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import easyocr
import uuid
import os

app = Flask(__name__)

UPLOAD_FOLDER = 'static/uploads'
RESULT_FOLDER = 'static/results'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

model = YOLO("kaggle/working/runs/detect/train2/weights/best.pt")
reader = easyocr.Reader(['th'])

def save_uploaded_file(file):
    filename = f"{uuid.uuid4().hex}.jpg"
    path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(path)
    return filename, path

def detect_license_plate(image_np, image_pil):
    results = model.predict(image_np, conf=0.5, verbose=False)
    if len(results[0].boxes) == 0:
        return None, image_pil

    draw = ImageDraw.Draw(image_pil)
    font = ImageFont.truetype("THSarabunNew.ttf", 36)

    biggest_box = max(results[0].boxes.xyxy, key=lambda b: (b[2]-b[0]) * (b[3]-b[1]))
    x1, y1, x2, y2 = map(int, biggest_box)
    pad = 8
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(image_np.shape[1], x2 + pad), min(image_np.shape[0], y2 + pad)

    crop = image_np[y1:y2, x1:x2]
    text = " ".join([r[1] for r in reader.readtext(crop)])

    draw.rectangle([(x1, y1), (x2, y2)], outline="green", width=3)
    if text:
        label = f"📌 ป้ายทะเบียน : {text}"
        text_size = draw.textbbox((0, 0), label, font=font)
        padding_x, padding_y = 15, 8
        box_w = text_size[2] - text_size[0] + padding_x * 2
        box_h = text_size[3] - text_size[1] + padding_y * 2
        label_bg = [10, 10, 10 + box_w, 10 + box_h]
        draw.rectangle(label_bg, fill="white", outline="purple", width=2)
        draw.text((10 + padding_x, 10 + padding_y), label, fill="blue", font=font)

    return text, image_pil

@app.route('/', methods=['GET', 'POST'])
def index():
    plate_text = None
    result_img_path = None

    if request.method == 'POST' and 'image' in request.files:
        file = request.files['image']
        filename, path = save_uploaded_file(file)

        image = Image.open(path).convert("RGB")
        img_np = np.array(image)

        plate_text, final_image = detect_license_plate(img_np, image)
        result_img_path = os.path.join(RESULT_FOLDER, filename)
        final_image.save(result_img_path)

    return render_template('index.html', result_img=result_img_path, plate_text=plate_text)

if __name__ == '__main__':
    app.run(debug=True)
