import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import re
import sys
import atexit
import shutil
import threading
import subprocess
import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, Response

# ==========================================
# 1. CONFIG
# ==========================================
MODEL_PATH = "mo_hinh_phanloai_hoa.keras"
IMG_SIZE = (180, 180)
PORT = 5001
flower_names = ["daisy", "dandelion", "rose", "sunflower", "tulip"]

# ==========================================
# 2. LOAD MODEL
# ==========================================
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")


# ==========================================
# 3. PREPROCESS + PREDICT
# ==========================================
def preprocess_image(image):
    if isinstance(image, str):
        image = cv2.imread(image)
        if image is None:
            raise ValueError("Khong the doc anh!")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, IMG_SIZE)
    return np.expand_dims(image, axis=0)  # không chia 255: model có Rescaling bên trong


def predict_flower(image):
    logits = model.predict(preprocess_image(image), verbose=0)[0]
    probabilities = tf.nn.softmax(logits).numpy()
    idx = int(np.argmax(probabilities))
    return flower_names[idx], probabilities[idx] * 100, probabilities


# ==========================================
# 4. CAMERA OPENCV (python app.py --local 1)
# ==========================================
def predict_from_camera(camera_id=0):
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print("Khong the mo camera!")
        return
    print("Camera started! Press Q to exit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Khong the doc frame!")
            break
        flower, conf, _ = predict_flower(frame)
        cv2.putText(frame, f"{flower}: {conf:.2f}%", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imshow("Flower Classification", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


# ==========================================
# 5. WEB
# ==========================================
app = Flask(__name__)

HTML = """<!doctype html>
<html lang="vi"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Nhận dạng hoa</title>
<style>
 body{font-family:sans-serif;background:#111;color:#eee;text-align:center;margin:0;padding:12px}
 video{width:100%;max-width:640px;border-radius:8px;background:#000}
 #label{font-size:1.8em;margin:12px;color:#4f4;min-height:1.2em}
 #all{font-size:.95em;color:#aaa;white-space:pre-line}
 select,button{font-size:1em;padding:8px;margin:4px}
</style></head><body>
<h2>Nhận dạng hoa</h2>
<div><select id="cams"></select> <button id="start">Mở camera</button></div>
<div id="label">...</div>
<div id="all"></div>
<video id="v" autoplay playsinline muted></video>
<canvas id="c" style="display:none"></canvas>
<script>
const v = document.getElementById('v'), c = document.getElementById('c');
const sel = document.getElementById('cams'), out = document.getElementById('label');
const all = document.getElementById('all');
let stream = null, busy = false;

async function listCams() {
  let tmp;
  try { tmp = await navigator.mediaDevices.getUserMedia({video: {facingMode: 'environment'}}); }
  catch { tmp = await navigator.mediaDevices.getUserMedia({video: true}); }
  tmp.getTracks().forEach(t => t.stop());
  const devs = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'videoinput');
  sel.innerHTML = devs.map((d, i) =>
    `<option value="${d.deviceId}">${d.label || 'Camera ' + (i + 1)}</option>`).join('');
  const back = [...sel.options].find(o => /back|rear|environment|sau/i.test(o.text));
  if (back) sel.value = back.value;
}

async function start() {
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = await navigator.mediaDevices.getUserMedia({
    video: {deviceId: {exact: sel.value}, width: {ideal: 640}, height: {ideal: 480}}
  });
  v.srcObject = stream;
}

async function tick() {
  if (busy || !stream || v.videoWidth === 0) return;
  busy = true;
  c.width = v.videoWidth; c.height = v.videoHeight;
  c.getContext('2d').drawImage(v, 0, 0);
  const blob = await new Promise(r => c.toBlob(r, 'image/jpeg', 0.8));
  try {
    const res = await fetch('/predict', {method: 'POST', body: blob});
    const j = await res.json();
    if (j.error) { out.textContent = 'lỗi: ' + j.error; }
    else {
      out.textContent = j.label + ': ' + j.conf.toFixed(2) + '%';
      all.textContent = j.all.map(a => a.name + ': ' + a.p.toFixed(1) + '%').join('\\n');
    }
  } catch (e) { out.textContent = 'lỗi: ' + e; }
  busy = false;
}

const showErr = e => out.textContent = 'Lỗi camera: ' + e;
document.getElementById('start').onclick = () => start().catch(showErr);
sel.onchange = () => start().catch(showErr);
if (!navigator.mediaDevices) {
  out.textContent = 'Trình duyệt chặn camera: hãy mở bằng https:// hoặc localhost';
} else {
  listCams().then(start).catch(showErr);
  setInterval(tick, 500);
}
</script></body></html>"""


@app.route("/")
def index():
    return Response(HTML, mimetype="text/html")


@app.route("/predict", methods=["POST"])
def predict():
    frame = cv2.imdecode(np.frombuffer(request.data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify(error="ảnh không hợp lệ"), 400
    flower, conf, probs = predict_flower(frame)
    return jsonify(
        label=flower,
        conf=float(conf),
        all=[{"name": n, "p": float(probs[i] * 100)} for i, n in enumerate(flower_names)],
    )


# ==========================================
# 6. CLOUDFLARE TUNNEL (tự chạy, in link HTTPS)
# ==========================================
def start_tunnel():
    exe = shutil.which("cloudflared")
    if not exe:
        print("Chưa có cloudflared -> chỉ dùng được trên laptop: http://localhost:%d" % PORT)
        print("Cài: winget install Cloudflare.cloudflared (xong đóng mở lại terminal)")
        return

    proc = subprocess.Popen(
        [exe, "tunnel", "--url", f"http://localhost:{PORT}", "--no-autoupdate"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    atexit.register(proc.terminate)

    def watch():
        for line in proc.stdout:
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
            if m:
                print("\n  ==============================================")
                print(f"  Mở link này trên điện thoại: {m.group(0)}")
                print("  ==============================================\n")
                break
        for _ in proc.stdout:  # đọc tiếp để pipe không bị đầy
            pass

    threading.Thread(target=watch, daemon=True).start()


# ==========================================
# 7. MAIN
# ==========================================
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--local":
        predict_from_camera(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    else:
        print(f"\n  Laptop: http://localhost:{PORT}")
        if "--no-tunnel" not in sys.argv:
            start_tunnel()
        app.run(host="0.0.0.0", port=PORT, threaded=True)