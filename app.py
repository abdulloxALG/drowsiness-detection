import base64
import time

import cv2
import numpy as np
from flask import Flask, request, jsonify

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024

# Har bir foydalanuvchining holati alohida saqlanadi
holatlar = {}

HTML = """<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Drowsiness Detection</title>
<style>
body{font-family:sans-serif;text-align:center;margin:20px}
video{width:100%;max-width:480px;transform:scaleX(-1);background:#000}
button{padding:10px 20px;font-size:16px}
</style>
<h1>Driver Drowsiness Detection</h1>
<video id="video" autoplay playsinline muted></video>
<p><button id="tugma">Kamerani yoqish</button></p>
<h2 id="natija"></h2>
<canvas id="rasm" width="640" height="480" hidden></canvas>
<script>
const id = String(Math.random()).slice(2);
async function yubor() {
  rasm.getContext("2d").drawImage(video, 0, 0, 640, 480);
  try {
    const r = await fetch("/kadr", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({id: id, rasm: rasm.toDataURL("image/jpeg", 0.7)})
    });
    const j = await r.json();
    natija.textContent = j.xato || j.holat;
    natija.style.color = j.holat === "DROWSINESS WARNING!" ? "red" : "green";
  } catch (e) {
    natija.textContent = "Server bilan aloqa yo'q";
  }
  setTimeout(yubor, 200);
}
tugma.onclick = async () => {
  try {
    video.srcObject = await navigator.mediaDevices.getUserMedia({video: true});
    await video.play();
    tugma.hidden = true;
    yubor();
  } catch (e) {
    natija.textContent = "Kameraga ruxsat berilmadi";
  }
};
</script>
"""

@app.route("/")
def bosh():
    return HTML

@app.route("/kadr", methods=["POST"])
def kadr_tekshir():
    malumot = request.get_json(silent=True) or {}
    try:
        baytlar = base64.b64decode(malumot["rasm"].split(",", 1)[1])
        kadr = cv2.imdecode(np.frombuffer(baytlar, np.uint8), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(cv2.flip(kadr, 1), cv2.COLOR_BGR2GRAY)
        kalit = str(malumot["id"])
    except Exception:
        return jsonify(xato="Rasm o'qilmadi"), 400

    hozir = time.time()
    # 10 daqiqadan beri kadr yubormaganlarni o'chirish
    for k in [k for k, v in holatlar.items() if hozir - v["oxirgi"] > 600]:
        del holatlar[k]

    s = holatlar.setdefault(
        kalit, {"namuna": None, "start": None, "kalibrlash": hozir + 3})
    s["oxirgi"] = hozir

    h, w = gray.shape
    koz = gray[int(h * 0.25):int(h * 0.45), int(w * 0.25):int(w * 0.75)]
    koz = cv2.resize(koz, (200, 60))

    if hozir < s["kalibrlash"] or s["namuna"] is None:
        if s["namuna"] is None:
            s["namuna"] = koz
        else:
            s["namuna"] = cv2.addWeighted(s["namuna"], 0.9, koz, 0.1, 0)
        return jsonify(holat="CALIBRATING")

    farq = cv2.absdiff(s["namuna"], koz)
    _, mask = cv2.threshold(farq, 25, 255, cv2.THRESH_BINARY)
    oq = cv2.countNonZero(mask)

    holat = "NORMAL"
    if oq > 1800:
        if s["start"] is None:
            s["start"] = hozir
        if hozir - s["start"] >= 2:
            holat = "DROWSINESS WARNING!"
    else:
        s["start"] = None

    return jsonify(holat=holat, farq=oq)

if __name__ == "__main__":
    app.run(debug=True)
