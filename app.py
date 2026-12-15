"""
Hand Gesture Digit Detector — Streamlit Cloud & Local Ready
Menggunakan YOLOv8 custom model + streamlit-webrtc dengan konfigurasi STUN/TURN.

Jalankan lokal:
    streamlit run app.py
"""

import os
import av
import cv2
import time
import threading
import numpy as np
import streamlit as st
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode

# ── Konfigurasi ──────────────────────────────────────────────────────────────
MODEL_PATH     = "runs/hand_gesture/weights/best.pt"
CONF_THRESHOLD = 0.5

# Label dan emoji per angka
DIGIT_INFO = {
    "0": {"emoji": "🤙", "label": "Zero",  "color": "#6366f1"},
    "1": {"emoji": "☝️",  "label": "One",   "color": "#3b82f6"},
    "2": {"emoji": "✌️",  "label": "Two",   "color": "#10b981"},
    "3": {"emoji": "🤟",  "label": "Three", "color": "#f59e0b"},
    "4": {"emoji": "🖖",  "label": "Four",  "color": "#ef4444"},
    "5": {"emoji": "🖐️", "label": "Five",  "color": "#8b5cf6"},
}

# Warna bounding box per kelas (BGR)
BOX_COLORS = {
    0: (99,  102, 241),
    1: (59,  130, 246),
    2: (16,  185, 129),
    3: (245, 158,  11),
    4: (239,  68,  68),
    5: (139,  92, 246),
}

# ── Konfigurasi STUN & TURN Server (Anti Stuck Koneksi) ──────────────────────
def get_rtc_configuration() -> dict:
    ice_servers = [
        {"urls": ["stun:stun.l.google.com:19302"]},
        {"urls": ["stun:stun1.l.google.com:19302"]},
        {"urls": ["stun:stun2.l.google.com:19302"]},
        {"urls": ["stun:stun.relay.metered.ca:80"]},
    ]

    # Otomatis baca kredensial TURN dari Streamlit Secrets jika sudah diatur
    turn_username = st.secrets.get("TURN_USERNAME", os.getenv("TURN_USERNAME", ""))
    turn_credential = st.secrets.get("TURN_CREDENTIAL", os.getenv("TURN_CREDENTIAL", ""))

    if turn_username and turn_credential:
        ice_servers.append(
            {
                "urls": [
                    "turn:a.relay.metered.ca:80",
                    "turn:a.relay.metered.ca:80?transport=tcp",
                    "turn:a.relay.metered.ca:443",
                    "turn:a.relay.metered.ca:443?transport=tcp",
                ],
                "username": turn_username,
                "credential": turn_credential,
            }
        )

    return {"iceServers": ice_servers}

# ── Halaman Streamlit ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Hand Gesture Detector",
    page_icon="🖐️",
    layout="centered",
)

st.title("🖐️ Hand Gesture Digit Detector")
st.caption(f"Model: `{MODEL_PATH}` · Confidence ≥ {CONF_THRESHOLD}")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Pengaturan")
    conf_slider = st.slider(
        "Confidence threshold", 0.10, 0.95, CONF_THRESHOLD, 0.05,
        help="Turunkan jika deteksi terlalu sedikit, naikkan jika terlalu banyak false positive."
    )
    mirror_cam = st.checkbox("Mirror kamera (Horizontal)", value=True)
    st.divider()
    st.markdown("**Kelas yang dideteksi:**")
    for digit, info in DIGIT_INFO.items():
        st.markdown(f"{info['emoji']} `{digit}` — {info['label']}")

# ── Load model (cache agar tidak reload setiap frame) ─────────────────────────
@st.cache_resource
def load_model(path: str) -> YOLO:
    return YOLO(path)

model = load_model(MODEL_PATH)

# ── Fungsi helper gambar bounding box ─────────────────────────────────────────
def draw_boxes(frame: np.ndarray, results, conf_thresh: float) -> tuple[np.ndarray, list[dict]]:
    """Gambar bounding box + label pada frame, kembalikan annotated + list deteksi."""
    annotated  = frame.copy()
    detections = []

    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            conf = float(box.conf[0])
            if conf < conf_thresh:
                continue
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label  = model.names.get(cls_id, str(cls_id))
            color  = BOX_COLORS.get(cls_id, (255, 255, 255))

            # Bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Background label
            text = f"{label}  {conf:.0%}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.rectangle(annotated, (x1, y1 - th - 12), (x1 + tw + 6, y1), color, -1)
            cv2.putText(
                annotated, text,
                (x1 + 3, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 255, 255), 2, cv2.LINE_AA,
            )
            detections.append({"cls_id": cls_id, "label": label, "conf": conf})

    return annotated, detections

# ── Video Processor untuk WebRTC ──────────────────────────────────────────────
class HandGestureProcessor(VideoProcessorBase):
    def __init__(self) -> None:
        self.conf_thresh = CONF_THRESHOLD
        self.mirror = True
        self.lock = threading.Lock()
        self.latest_detections: list[dict] = []
        self.fps = 0.0
        self._fps_time = time.time()
        self._frame_count = 0

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")

        if self.mirror:
            img = cv2.flip(img, 1)

        # Inferensi YOLOv8
        results = model.predict(img, conf=self.conf_thresh, verbose=False)
        annotated, detections = draw_boxes(img, results, self.conf_thresh)

        # Hitung FPS
        self._frame_count += 1
        elapsed = time.time() - self._fps_time
        if elapsed >= 1.0:
            self.fps = self._frame_count / elapsed
            self._fps_time = time.time()
            self._frame_count = 0

        # Overlay FPS pada video
        cv2.putText(
            annotated, f"FPS {self.fps:.1f}",
            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
            (0, 230, 0), 2, cv2.LINE_AA,
        )

        # Simpan hasil terbaru secara thread-safe untuk UI kartu di bawah video
        with self.lock:
            self.latest_detections = detections

        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

# ── Streamer Kamera Browser ───────────────────────────────────────────────────
ctx = webrtc_streamer(
    key="hand-gesture-detector",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=HandGestureProcessor,
    media_stream_constraints={"video": {"width": 640, "height": 480}, "audio": False},
    rtc_configuration=get_rtc_configuration(),
    async_processing=True,
)

# Sinkronkan perubahan slider sidebar ke processor secara real-time
if ctx.video_processor:
    ctx.video_processor.conf_thresh = conf_slider
    ctx.video_processor.mirror = mirror_cam

st.divider()

# ── Komponen UI Kartu & Metrics (Auto-refresh tiap 0.3 detik saat aktif) ──────
@st.fragment(run_every=0.3)
def render_live_results():
    if not ctx.state.playing or not ctx.video_processor:
        st.info("👆 Klik tombol **START** di atas dan izinkan akses kamera browser.")
        return

    with ctx.video_processor.lock:
        detections = list(ctx.video_processor.latest_detections)
        current_fps = ctx.video_processor.fps

    if not detections:
        st.info("👋 Tunjukkan tangan ke kamera…")
    else:
        best = max(detections, key=lambda d: d["conf"])
        digit = best["label"]
        info  = DIGIT_INFO.get(digit, {"emoji": "❓", "label": digit, "color": "#64748b"})

        st.markdown(
            f"""
            <div style="
                background: {info['color']}18;
                border: 2px solid {info['color']};
                border-radius: 16px;
                padding: 24px 32px;
                text-align: center;
                margin: 8px 0;
            ">
                <div style="font-size: 72px; line-height: 1;">{info['emoji']}</div>
                <div style="font-size: 48px; font-weight: 800; color: {info['color']}; margin: 8px 0;">
                    {digit}
                </div>
                <div style="font-size: 22px; color: #475569; font-weight: 500;">
                    {info['label']}
                </div>
                <div style="font-size: 14px; color: #94a3b8; margin-top: 8px;">
                    confidence: {best['conf']:.1%}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if len(detections) > 1:
            cols = st.columns(min(len(detections), 5))
            for col, d in zip(cols, detections):
                di = DIGIT_INFO.get(d["label"], {"emoji": "❓", "label": d["label"], "color": "#64748b"})
                col.markdown(
                    f"<div style='text-align:center; font-size:28px'>{di['emoji']}</div>"
                    f"<div style='text-align:center; font-weight:700; color:{di['color']}'>{d['label']}</div>"
                    f"<div style='text-align:center; font-size:12px; color:#94a3b8'>{d['conf']:.0%}</div>",
                    unsafe_allow_html=True,
                )

    st.markdown(
        f"**FPS:** `{current_fps:.1f}` &nbsp;|&nbsp; "
        f"**Deteksi:** `{len(detections)}` objek &nbsp;|&nbsp; "
        f"**Threshold:** `{conf_slider:.0%}`"
    )

render_live_results()
