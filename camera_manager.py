"""
camera_manager.py
------------------
Gestor web de cámaras IP y webcams con detección de fuego, humo, EPP,
caídas e intrusión por IA (YOLOv8 / ultralytics >= 8.1).

Requisitos:
    pip install flask opencv-python ultralytics huggingface_hub ultralyticsplus

Nota: si el modelo PPE antiguo da error de compatibilidad, borra la caché:
    rm -rf ~/.cache/huggingface/hub/models--keremberke--yolov8m-hard-hat-detection/

Uso:
    python3 camera_manager.py
    Abre: http://localhost:5000
"""

import cv2
import json
import os
import threading
import time
import uuid
import datetime
import smtplib
import ssl
import base64
import hashlib
import secrets
import urllib.parse
import requests as _requests
from email.message import EmailMessage
from functools import wraps
from flask import Flask, Response, jsonify, render_template_string, request, session, redirect, url_for

app = Flask(__name__)
app.secret_key = secrets.token_hex(32)   # se regenera al reiniciar (sessions se invalidan)

# ── Directorios ──────────────────────────────────────────────────────────────
os.makedirs("fire_photos",      exist_ok=True)
os.makedirs("fire_recordings",  exist_ok=True)
os.makedirs("video_uploads",    exist_ok=True)

VIDEO_UPLOADS_DIR = "video_uploads"
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".flv", ".ts"}

# ── Almacenamiento de configuración ──────────────────────────────────────────
CONFIG_FILE      = "cameras_config.json"
SMTP_FILE        = "smtp_config.json"
FRACTTAL_FILE    = "fracttal_config.json"
WHATSAPP_FILE    = "whatsapp_config.json"
USERS_FILE       = "users_config.json"
MODEL_PARAMS_FILE= "model_params.json"

# ── Parámetros de modelos IA ──────────────────────────────────────────────────
_MODEL_PARAMS_DEFAULTS = {
    "fire":      {"conf": 0.35, "imgsz": 640},
    "smoke":     {"conf": 0.45, "imgsz": 416},
    "ppe":       {"conf": 0.55, "imgsz": 416},
    "fall":      {"conf": 0.55, "imgsz": 416},
    "intrusion": {"conf": 0.45, "imgsz": 416},
    "general":   {"consec_needed": 3, "detect_every": 3},
}
_model_params: dict = {}

def load_model_params() -> dict:
    global _model_params
    if os.path.exists(MODEL_PARAMS_FILE):
        with open(MODEL_PARAMS_FILE) as f:
            stored = json.load(f)
        result = {}
        for k, v in _MODEL_PARAMS_DEFAULTS.items():
            result[k] = {**v, **stored.get(k, {})}
        _model_params = result
    else:
        _model_params = {k: dict(v) for k, v in _MODEL_PARAMS_DEFAULTS.items()}
    return _model_params

def save_model_params(params: dict):
    global _model_params
    _model_params = params
    with open(MODEL_PARAMS_FILE, "w") as f:
        json.dump(params, f, indent=2)

def get_model_params(detector: str) -> dict:
    if not _model_params:
        load_model_params()
    return _model_params.get(detector, dict(_MODEL_PARAMS_DEFAULTS.get(detector, {})))

# Cargar al inicio
load_model_params()

# ── Autenticación ─────────────────────────────────────────────────────────────
def _hash(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()

def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE) as f:
            return json.load(f)
    # Credenciales por defecto: admin / admin1234
    default = {"admin": _hash("admin1234")}
    with open(USERS_FILE, "w") as f:
        json.dump(default, f, indent=2)
    return default

def check_credentials(username: str, password: str) -> bool:
    users = load_users()
    return users.get(username) == _hash(password)

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("logged_in"):
            if request.is_json or request.path.startswith("/api/"):
                return jsonify({"error": "no autenticado"}), 401
            return redirect("/login")
        return f(*args, **kwargs)
    return decorated


def load_config():
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE) as f:
            return json.load(f)
    return {}

def save_config(cameras):
    with open(CONFIG_FILE, "w") as f:
        json.dump(cameras, f, indent=2)

def load_smtp():
    if os.path.exists(SMTP_FILE):
        with open(SMTP_FILE) as f:
            return json.load(f)
    return {
        "host":     "smtp.gmail.com",
        "port":     587,
        "user":     "",
        "password": "",
        "use_tls":  True,
        "enabled":  False,
    }

def save_smtp(cfg):
    with open(SMTP_FILE, "w") as f:
        json.dump(cfg, f, indent=2)


# ── WhatsApp (Callmebot) ──────────────────────────────────────────────────────
def load_whatsapp():
    if os.path.exists(WHATSAPP_FILE):
        with open(WHATSAPP_FILE) as f:
            return json.load(f)
    return {"enabled": False, "phone": "", "apikey": "", "cooldown": 15}

def save_whatsapp(cfg):
    with open(WHATSAPP_FILE, "w") as f:
        json.dump(cfg, f, indent=2)

_wa_last_times = {}   # {alert_type: timestamp}
_wa_lock       = threading.Lock()

def send_whatsapp_alert(cam_name: str, alert_type: str):
    """Envía un mensaje de WhatsApp via Callmebot al detectar una alerta."""
    cfg = load_whatsapp()
    if not cfg.get("enabled") or not cfg.get("phone") or not cfg.get("apikey"):
        return
    cooldown_sec = int(cfg.get("cooldown", 15)) * 60
    with _wa_lock:
        last = _wa_last_times.get(alert_type, 0)
        if time.time() - last < cooldown_sec:
            return
        _wa_last_times[alert_type] = time.time()

    labels = {
        "fire":      "🔥 FUEGO DETECTADO",
        "smoke":     "💨 HUMO DETECTADO",
        "ppe":       "🦺 EPP NO CUMPLIDO",
        "fall":      "🚨 CAÍDA DETECTADA",
        "intrusion": "🚷 INTRUSIÓN DETECTADA",
    }
    ts   = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    text = f"{labels.get(alert_type,'⚠️ ALERTA')}\nCámara: {cam_name}\nHora: {ts}"
    url  = (f"https://api.callmebot.com/whatsapp.php"
            f"?phone={cfg['phone']}&text={urllib.parse.quote(text)}&apikey={cfg['apikey']}")

    def _send():
        try:
            r = _requests.get(url, timeout=10)
            print(f"📱 WhatsApp enviado a {cfg['phone']} ({alert_type}): HTTP {r.status_code}")
        except Exception as e:
            print(f"⚠️ Error WhatsApp: {e}")

    threading.Thread(target=_send, daemon=True).start()


# ── Fracttal IoT ──────────────────────────────────────────────────────────────
def load_fracttal():
    if os.path.exists(FRACTTAL_FILE):
        with open(FRACTTAL_FILE) as f:
            return json.load(f)
    return {
        "enabled":          False,
        "api_url":          "https://box.fracttal.com/iot/advantech/io_log",
        "user":             "",
        "password":         "",
        "mac":              "00:00:00:00:00:01",
        "uid":              "FRACTTAL_X/00:00:00:00:00:01",
        "alarm_cooldown":   30,    # segundos mínimos entre envíos en alarma
        "normal_interval":  15,    # minutos entre envíos en estado normal
    }

def save_fracttal(cfg):
    with open(FRACTTAL_FILE, "w") as f:
        json.dump(cfg, f, indent=2)

def _utc_now_z():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%Sz")

def _basic_auth(user, password):
    return "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()


class FractalIoTSender:
    """Envía eventos PE=1 (alarma) y PE=0 (normal) a la API IoT de Fracttal."""

    def __init__(self):
        self._lock            = threading.Lock()
        self._last_alarm_time = 0
        self._last_normal_time= 0
        self._normal_thread   = None
        self._running         = False
        self.last_status      = "—"
        self._start_normal_loop()

    # ── envío genérico ────────────────────────────────────────────────────────
    def _post(self, pe: int) -> tuple[bool, str]:
        cfg = load_fracttal()
        if not cfg.get("enabled") or not cfg.get("user") or not cfg.get("password"):
            return False, "no configurado"
        payload = {
            "PE":     pe,
            "TIME":   _utc_now_z(),
            "UID":    cfg.get("uid",  "FRACTTAL_X/00:00:00:00:00:01"),
            "MAC":    cfg.get("mac",  "00:00:00:00:00:01"),
            "Record": [[0, 0, 23, pe]],
        }
        headers = {
            "Content-Type":  "application/json",
            "Authorization": _basic_auth(cfg["user"], cfg["password"]),
        }
        try:
            r = _requests.post(cfg["api_url"], json=payload, headers=headers, timeout=5)
            msg = f"HTTP {r.status_code}"
            print(f"[Fracttal] PE={pe} → {msg}")
            return r.status_code < 300, msg
        except Exception as e:
            print(f"[Fracttal] error: {e}")
            return False, str(e)

    # ── alarma (PE=1) ─────────────────────────────────────────────────────────
    def send_alarm(self, alert_type: str = ""):
        cfg = load_fracttal()
        cooldown = int(cfg.get("alarm_cooldown", 30))
        with self._lock:
            if time.time() - self._last_alarm_time < cooldown:
                return
            self._last_alarm_time = time.time()
        def _go():
            ok, msg = self._post(1)
            self.last_status = f"ALARMA {alert_type} → {msg}"
        threading.Thread(target=_go, daemon=True).start()

    # ── normal (PE=0) periódico ───────────────────────────────────────────────
    def _start_normal_loop(self):
        self._running = True
        def _loop():
            while self._running:
                cfg = load_fracttal()
                if cfg.get("enabled"):
                    interval = int(cfg.get("normal_interval", 15)) * 60
                    if time.time() - self._last_normal_time >= interval:
                        ok, msg = self._post(0)
                        self._last_normal_time = time.time()
                        self.last_status = f"NORMAL → {msg}"
                time.sleep(30)
        self._normal_thread = threading.Thread(target=_loop, daemon=True)
        self._normal_thread.start()

    # ── test de conexión ──────────────────────────────────────────────────────
    def test(self) -> dict:
        ok, msg = self._post(0)
        return {"ok": ok, "message": msg}


fracttal_sender = FractalIoTSender()


# ── Envío de correo de alerta ─────────────────────────────────────────────────
def send_alert_email(cam_name: str, alert_type: str, photo_path: str, recipient: str):
    """Envía un correo con la foto de evidencia al destinatario configurado en la cámara."""
    smtp = load_smtp()
    if not smtp.get("enabled") or not smtp.get("user") or not recipient:
        return

    icon  = "🔥" if alert_type == "fire" else "🦺"
    label = "FUEGO DETECTADO" if alert_type == "fire" else "EPP NO CUMPLIDO"
    ts    = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    msg = EmailMessage()
    msg["Subject"] = f"{icon} Alerta {label} — Cámara: {cam_name} — {ts}"
    msg["From"]    = smtp["user"]
    msg["To"]      = recipient
    msg.set_content(
        f"Se activó una alerta de {'fuego' if alert_type == 'fire' else 'incumplimiento de EPP'} "
        f"en la cámara «{cam_name}».\n\n"
        f"Fecha y hora: {ts}\n"
        f"Tipo de alerta: {label}\n\n"
        f"Se adjunta la foto de evidencia.\n\n"
        f"— Camera Manager"
    )

    # Adjuntar foto si existe
    if os.path.exists(photo_path):
        with open(photo_path, "rb") as f:
            img_data = f.read()
        msg.add_attachment(img_data, maintype="image", subtype="jpeg",
                           filename=os.path.basename(photo_path))

    def _send():
        try:
            port = int(smtp.get("port", 587))
            host = smtp.get("host", "smtp.gmail.com")
            if smtp.get("use_tls", True):
                context = ssl.create_default_context()
                with smtplib.SMTP(host, port) as server:
                    server.ehlo()
                    server.starttls(context=context)
                    server.login(smtp["user"], smtp["password"])
                    server.send_message(msg)
            else:
                with smtplib.SMTP_SSL(host, port) as server:
                    server.login(smtp["user"], smtp["password"])
                    server.send_message(msg)
            print(f"✉ Correo de alerta enviado a {recipient} ({label} — {cam_name})")
        except Exception as e:
            print(f"⚠ Error al enviar correo: {e}")

    threading.Thread(target=_send, daemon=True).start()


# ── Detector de fuego con YOLOv8 ─────────────────────────────────────────────
class FireDetector:
    def __init__(self):
        self.model  = None
        self.ready  = False
        self.status = "loading"
        threading.Thread(target=self._load_model, daemon=True).start()

    def _load_model(self):
        """
        Estrategia de carga (en orden):
          1. arnabdhar/YOLOv8-Fire-Detection  — ultralytics nativo, sin dependencias extras
          2. firefly-zero/yolov8-fire          — alternativa ultralytics nativa
          3. Fallback: detección por color HSV (siempre disponible)
        """
        from huggingface_hub import hf_hub_download
        from ultralytics import YOLO

        # Candidatos en orden de preferencia: primero modelos más robustos
        _candidates = [
            ("best-of-fire/yolov8m-fire-detection",  "best.pt"),   # YOLOv8m — mayor precisión
            ("arnabdhar/YOLOv8-Fire-Detection",       "best.pt"),   # probado, funciona
            ("firefly-zero/yolov8-fire",              "best.pt"),   # fallback alternativo
            ("keremberke/yolov8-fire-detection",      "best.pt"),   # keremberke
        ]
        for repo_id, filename in _candidates:
            try:
                print(f"[Fire] Descargando desde {repo_id} ...")
                path = hf_hub_download(repo_id=repo_id, filename=filename)
                self.model  = YOLO(path)
                self.ready  = True
                self.status = "ready"
                print(f"[Fire] ✓ Modelo listo ({repo_id}).")
                return
            except Exception as e:
                print(f"[Fire] ✗ {repo_id}: {e}")
        self.status = "fallback: color"
        self.ready  = True   # color fallback siempre disponible
        print("[Fire] ⚠ Sin modelo YOLO — usando detección por color HSV.")

    def detect(self, frame):
        """Devuelve (fire_detected: bool, boxes: list, annotated_frame)."""
        if self.ready and self.model:
            return self._yolo_detect(frame)
        return self._color_detect(frame)

    @staticmethod
    def _region_has_fire_colors(frame, x1, y1, x2, y2, min_ratio: float = 0.08) -> bool:
        """
        Valida que la región del bounding box realmente tenga colores de fuego.
        Devuelve False si la región es mayormente fría/gris → falso positivo descartado.
        min_ratio: fracción mínima de píxeles con color cálido sobre el total de la región.
        """
        import numpy as np
        roi = frame[max(0, y1):y2, max(0, x1):x2]
        if roi.size == 0:
            return True   # sin ROI válida → no filtrar
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        # Rojos/naranjas/amarillos calientes (fuego real)
        m1 = cv2.inRange(hsv, np.array([0,  80,  80]), np.array([35, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([165, 80,  80]), np.array([180, 255, 255]))
        warm = cv2.bitwise_or(m1, m2)
        ratio = float(np.count_nonzero(warm)) / float(roi.shape[0] * roi.shape[1])
        return ratio >= min_ratio

    def _yolo_detect(self, frame):
        import numpy as np
        p       = get_model_params("fire")
        conf_th = p.get("conf", 0.35)
        imgsz   = p.get("imgsz", 640)
        results = self.model(frame, verbose=False, conf=conf_th, imgsz=imgsz)
        boxes   = []
        out     = frame.copy()
        h_frame, w_frame = frame.shape[:2]
        min_area = (w_frame * h_frame) * 0.0008   # ignorar detecciones menores al 0.08% del frame
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf  = float(box.conf[0])
                label = r.names[int(box.cls[0])]
                # Ignorar clase 'smoke' — la gestiona SmokeDetector
                if label.lower() == "smoke":
                    continue
                w, h = x2 - x1, y2 - y1
                area = w * h
                # ── Filtro 1: área mínima ────────────────────────────────
                if area < min_area:
                    continue
                # ── Filtro 2: validación de color en la región ───────────
                if not self._region_has_fire_colors(frame, x1, y1, x2, y2):
                    continue
                boxes.append((x1, y1, w, h, conf, label))
                cv2.rectangle(out, (x1, y1), (x2, y2), (0, 60, 255), 2)
                cv2.putText(out, f"FUEGO {conf:.0%}", (x1, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 60, 255), 2)
        return len(boxes) > 0, boxes, out

    def _color_detect(self, frame):
        """Fallback: detección por rango de color rojo/naranja en HSV."""
        import numpy as np
        hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        m1   = cv2.inRange(hsv, np.array([0,  120, 100]), np.array([25, 255, 255]))
        m2   = cv2.inRange(hsv, np.array([170, 120, 100]), np.array([180, 255, 255]))
        mask = cv2.bitwise_or(m1, m2)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        out   = frame.copy()
        for c in cnts:
            if cv2.contourArea(c) > 800:
                x, y, w, h = cv2.boundingRect(c)
                boxes.append((x, y, w, h, 0.6, "fire"))
                cv2.rectangle(out, (x, y), (x+w, y+h), (0, 0, 255), 2)
                cv2.putText(out, "FUEGO", (x, y - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        return len(boxes) > 0, boxes, out


# ── Detector de EPP (casco + chaleco reflectivo) ─────────────────────────────
class PPEDetector:
    # Clases de INCUMPLIMIENTO — cubre nombres de múltiples modelos
    VIOLATION_CLASSES = {
        # iknow-ml / SenseTime style
        "no-hardhat", "no-vest", "no_hardhat", "no_vest",
        # keremberke style
        "NO-Hardhat", "NO-Safety Vest",
        # genérico
        "no helmet", "no vest", "no-helmet", "no-safety-vest",
        "NoHardhat", "NoVest", "without_helmet", "without_vest",
    }
    # Clases de CUMPLIMIENTO
    COMPLIANT_CLASSES = {
        "hardhat", "Hardhat", "helmet", "vest", "Safety Vest",
        "safety-vest", "safety_vest", "with_helmet", "with_vest",
    }

    def __init__(self):
        self.model  = None
        self.ready  = False
        self.status = "loading"
        threading.Thread(target=self._load_model, daemon=True).start()

    def _load_model(self):
        """
        Estrategia de carga (en orden):
          1. iknow-ml/yolov8-ppe-detection       — ultralytics nativo, detecta violaciones
          2. keremberke/yolov8-hard-hat-detection — requiere ultralyticsplus (opcional)
          3. Sin modelo → detección desactivada
        """
        import shutil, pathlib
        # Borrar caché del repo antiguo incompatible (yolov8m con ultralytics < 8.1)
        for stale in [
            "models--keremberke--yolov8m-hard-hat-detection",
        ]:
            old = pathlib.Path.home() / ".cache/huggingface/hub" / stale
            if old.exists():
                try:
                    shutil.rmtree(old)
                    print(f"[PPE] 🗑 Caché antiguo eliminado: {stale}")
                except Exception:
                    pass

        from huggingface_hub import hf_hub_download
        from ultralytics import YOLO

        # 1. Repo nativo ultralytics
        for repo_id, filename in [
            ("iknow-ml/yolov8-ppe-detection", "best.pt"),
            ("Benyamain/yolov8m-construction-site-ppe", "best.pt"),
        ]:
            try:
                print(f"[PPE] Descargando desde {repo_id} ...")
                path = hf_hub_download(repo_id=repo_id, filename=filename)
                self.model  = YOLO(path)
                self.ready  = True
                self.status = "ready"
                print(f"[PPE] ✓ Modelo listo ({repo_id}).")
                return
            except Exception as e:
                print(f"[PPE] ✗ {repo_id}: {e}")

        # 2. Keremberke (solo si ultralyticsplus está instalado)
        try:
            from ultralyticsplus import YOLO as UltraYOLO
            path = hf_hub_download(
                repo_id="keremberke/yolov8-hard-hat-detection", filename="best.pt")
            self.model  = UltraYOLO(path)
            self.ready  = True
            self.status = "ready"
            print("[PPE] ✓ Modelo listo (keremberke vía ultralyticsplus).")
            return
        except Exception as e:
            print(f"[PPE] ✗ keremberke/ultralyticsplus: {e}")

        self.status = "error: sin modelo EPP"
        print("[PPE] ⚠ Sin modelo disponible — detección PPE desactivada.")

    def detect(self, frame):
        """Devuelve (violation: bool, boxes: list, annotated_frame).
        violation=True cuando hay personas sin casco o sin chaleco."""
        if not (self.ready and self.model):
            return False, [], frame.copy()
        return self._yolo_detect(frame)

    def _yolo_detect(self, frame):
        p       = get_model_params("ppe")
        results = self.model(frame, verbose=False,
                             conf=p.get("conf", 0.55), imgsz=p.get("imgsz", 416))
        boxes    = []
        out      = frame.copy()
        violation = False
        h_frame, w_frame = frame.shape[:2]
        min_area  = (w_frame * h_frame) * 0.003   # persona debe ocupar ≥ 0.3% del frame
        min_px    = 35                              # lado mínimo en píxeles
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf  = float(box.conf[0])
                label = r.names[int(box.cls[0])]
                bw, bh = x2 - x1, y2 - y1
                # ── Filtro 1: tamaño mínimo ──────────────────────────────
                if bw * bh < min_area or bw < min_px or bh < min_px:
                    continue
                # ── Filtro 2: proporción — no aceptar boxes extremadamente
                #    horizontales (ruido de fondo, texto, señales)
                if bh > 0 and (bw / bh) > 3.5:
                    continue
                is_viol = label in self.VIOLATION_CLASSES
                if is_viol:
                    violation = True
                color = (0, 0, 220) if is_viol else (0, 200, 0)
                boxes.append((x1, y1, bw, bh, conf, label, is_viol))
                cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
                cv2.putText(out, f"{label} {conf:.0%}", (x1, y1-6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return violation, boxes, out


# ── Modos de detección → conjunto de detectores activos ──────────────────────
MODE_ACTIVE = {
    'none':       frozenset(),
    'fire':       frozenset({'fire'}),
    'smoke':      frozenset({'smoke'}),
    'ppe':        frozenset({'ppe'}),
    'fall':       frozenset({'fall'}),
    'intrusion':  frozenset({'intrusion'}),
    'fire_smoke': frozenset({'fire', 'smoke'}),
    'both':       frozenset({'fire', 'ppe'}),         # compatibilidad hacia atrás
    'safety':     frozenset({'ppe', 'fall', 'intrusion'}),
    'full':       frozenset({'fire', 'smoke', 'ppe', 'fall', 'intrusion'}),
}


# ── Detector de humo ──────────────────────────────────────────────────────────
class SmokeDetector:
    def __init__(self):
        self.model  = None
        self.ready  = False
        self.status = "loading"
        threading.Thread(target=self._load_model, daemon=True).start()

    def _load_model(self):
        """
        Estrategia de carga (en orden):
          1. arnabdhar/YOLOv8-Fire-Detection   — detecta 'fire' y 'smoke' como clases separadas
          2. keremberke/yolov8-smoke-detection  — requiere ultralyticsplus (opcional)
          3. Fallback: detección por color HSV (siempre disponible)
        """
        from huggingface_hub import hf_hub_download
        from ultralytics import YOLO

        # 1. Repo nativo: arnabdhar detecta smoke como clase junto a fire
        try:
            print("[Smoke] Descargando desde arnabdhar/YOLOv8-Fire-Detection ...")
            path = hf_hub_download(
                repo_id="arnabdhar/YOLOv8-Fire-Detection", filename="best.pt")
            self.model  = YOLO(path)
            self.status = "ready"
            print("[Smoke] ✓ Modelo listo (arnabdhar — clase 'smoke').")
        except Exception as e:
            print(f"[Smoke] ✗ arnabdhar: {e}")

        # 2. Keremberke (solo si ultralyticsplus está instalado)
        if not self.model:
            try:
                from ultralyticsplus import YOLO as UltraYOLO
                path = hf_hub_download(
                    repo_id="keremberke/yolov8-smoke-detection", filename="best.pt")
                self.model  = UltraYOLO(path)
                self.status = "ready"
                print("[Smoke] ✓ Modelo listo (keremberke vía ultralyticsplus).")
            except Exception as e:
                print(f"[Smoke] ✗ keremberke/ultralyticsplus: {e}")

        if not self.model:
            self.status = "fallback: color"
            print("[Smoke] ⚠ Sin modelo YOLO — usando detección por color HSV.")
        self.ready = True   # color fallback siempre disponible

    def detect(self, frame):
        if self.model:
            return self._yolo_detect(frame)
        return self._color_detect(frame)

    _SMOKE_LABELS = {"smoke", "Smoke", "humo", "Humo"}

    @staticmethod
    def _region_has_smoke_colors(frame, x1, y1, x2, y2, min_ratio: float = 0.10) -> bool:
        """
        Valida que la región tenga tonos grises/blanquecinos/humo.
        Descarta regiones muy coloridas (objetos brillantes, ropa de colores).
        """
        import numpy as np
        roi = frame[max(0, y1):y2, max(0, x1):x2]
        if roi.size == 0:
            return True
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        # Gris / blanco / beige — baja saturación y valor medio-alto
        gray_mask = cv2.inRange(hsv, np.array([0, 0, 60]), np.array([180, 70, 230]))
        # También gris oscuro de humo denso
        dark_mask = cv2.inRange(hsv, np.array([0, 0, 30]), np.array([180, 50, 140]))
        smoke_mask = cv2.bitwise_or(gray_mask, dark_mask)
        ratio = float(np.count_nonzero(smoke_mask)) / float(roi.shape[0] * roi.shape[1])
        return ratio >= min_ratio

    def _yolo_detect(self, frame):
        p       = get_model_params("smoke")
        results = self.model(frame, verbose=False,
                             conf=p.get("conf", 0.45), imgsz=p.get("imgsz", 416))
        boxes = []; out = frame.copy()
        h_frame, w_frame = frame.shape[:2]
        min_area = (w_frame * h_frame) * 0.001   # mínimo 0.1% del frame
        for r in results:
            for box in r.boxes:
                label = r.names[int(box.cls[0])]
                # Si el modelo también detecta fuego (arnabdhar), ignorar esa clase aquí
                if label.lower() == "fire":
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                w, h = x2 - x1, y2 - y1
                # ── Filtro 1: área mínima ────────────────────────────────
                if w * h < min_area:
                    continue
                # ── Filtro 2: validación de color gris/humo ──────────────
                if not self._region_has_smoke_colors(frame, x1, y1, x2, y2):
                    continue
                boxes.append((x1, y1, w, h, conf, label))
                cv2.rectangle(out, (x1,y1),(x2,y2),(160,160,160),2)
                cv2.putText(out, f"{label} {conf:.0%}", (x1,y1-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 2)
        return len(boxes) > 0, boxes, out

    def _color_detect(self, frame):
        import numpy as np
        hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([0, 0, 110]), np.array([180, 45, 215]))
        k    = np.ones((9,9), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []; out = frame.copy()
        for c in cnts:
            if cv2.contourArea(c) > 4000:
                x, y, w, h = cv2.boundingRect(c)
                boxes.append((x, y, w, h, 0.5, "smoke"))
                cv2.rectangle(out, (x,y),(x+w,y+h),(160,160,160),2)
                cv2.putText(out, "HUMO", (x,y-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 2)
        return len(boxes) > 0, boxes, out


# ── Detector de caídas ────────────────────────────────────────────────────────
class FallDetector:
    FALL_CLASSES = {"fall", "fallen", "Fall", "Fallen", "caida", "caída",
                    "fall-down", "fall_down"}

    def __init__(self):
        self.model       = None
        self._base_model = None
        self.ready       = False
        self.status      = "loading"
        threading.Thread(target=self._load_model, daemon=True).start()

    def _load_model(self):
        """
        Estrategia de carga (en orden):
          1. keremberke/yolov8-fall-detection — requiere ultralyticsplus (opcional)
          2. Wiqzard/yolov8_fall_detection    — ultralytics nativo (si existe)
          3. Fallback: YOLOv8n-COCO + heurística aspect-ratio (bounding box horizontal)
        """
        from ultralytics import YOLO

        # 1. Keremberke (solo si ultralyticsplus está instalado)
        try:
            from ultralyticsplus import YOLO as UltraYOLO
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(
                repo_id="keremberke/yolov8-fall-detection", filename="best.pt")
            self.model  = UltraYOLO(path)
            self.status = "ready"
            print("[Fall] ✓ Modelo listo (keremberke vía ultralyticsplus).")
        except Exception as e:
            print(f"[Fall] ✗ keremberke/ultralyticsplus: {e}")

        # 2. Repo nativo ultralytics
        if not self.model:
            try:
                from huggingface_hub import hf_hub_download
                path = hf_hub_download(
                    repo_id="Wiqzard/yolov8_fall_detection", filename="best.pt")
                self.model  = YOLO(path)
                self.status = "ready"
                print("[Fall] ✓ Modelo listo (Wiqzard).")
            except Exception as e:
                print(f"[Fall] ✗ Wiqzard: {e}")

        # 3. Fallback: YOLOv8n-COCO para heurística de postura
        if not self.model:
            try:
                self._base_model = YOLO('yolov8n.pt')
                self.status = "fallback: postura"
                print("[Fall] ✓ Heurística aspect-ratio lista (YOLOv8n-COCO).")
            except Exception as e2:
                self.status = f"error: {e2}"
                print(f"[Fall] ✗ No se pudo cargar YOLOv8n: {e2}")
        self.ready = True

    def detect(self, frame):
        if self.model:
            return self._yolo_detect(frame)
        if self._base_model:
            return self._heuristic_detect(frame)
        return False, [], frame.copy()

    def _yolo_detect(self, frame):
        p       = get_model_params("fall")
        results = self.model(frame, verbose=False,
                             conf=p.get("conf", 0.55), imgsz=p.get("imgsz", 416))
        boxes = []; out = frame.copy(); fall = False
        h_frame, w_frame = frame.shape[:2]
        min_area = (w_frame * h_frame) * 0.003   # persona debe ser visible
        min_px   = 30
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf  = float(box.conf[0])
                label = r.names[int(box.cls[0])]
                bw, bh = x2 - x1, y2 - y1
                # ── Filtro: tamaño mínimo ────────────────────────────────
                if bw * bh < min_area or bw < min_px or bh < min_px:
                    continue
                is_fall = label in self.FALL_CLASSES or any(
                    k in label.lower() for k in ('fall','fallen','caida','caída'))
                # Para clase 'fall' exigir que el bbox sea más ancho que alto
                # (persona caída ocupa más espacio horizontal)
                if is_fall and bh > 0 and (bw / bh) < 0.6:
                    is_fall = False   # demasiado vertical → probablemente de pie
                if is_fall: fall = True
                color = (0,0,200) if is_fall else (0,200,0)
                boxes.append((x1,y1,bw,bh,conf,label,is_fall))
                cv2.rectangle(out,(x1,y1),(x2,y2),color,2)
                cv2.putText(out, f"{'CAÍDA' if is_fall else label} {conf:.0%}",
                    (x1,y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return fall, boxes, out

    def _heuristic_detect(self, frame):
        """Persona caída: bounding box horizontal (ancho > alto × 1.5)."""
        results = self._base_model(frame, verbose=False, conf=0.45,
                                   imgsz=416, classes=[0])
        boxes = []; out = frame.copy(); fall = False
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf  = float(box.conf[0])
                w, h  = x2-x1, y2-y1
                is_fall = h > 0 and (w / h) > 1.5
                if is_fall: fall = True
                color = (0,0,200) if is_fall else (0,200,0)
                boxes.append((x1,y1,w,h,conf,'fallen' if is_fall else 'person',is_fall))
                cv2.rectangle(out,(x1,y1),(x2,y2),color,2)
                cv2.putText(out, "CAÍDA" if is_fall else "persona",
                    (x1,y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return fall, boxes, out


# ── Detector de intrusión (persona en zona) ───────────────────────────────────
class IntrusionDetector:
    def __init__(self):
        self.model  = None
        self.ready  = False
        self.status = "loading"
        threading.Thread(target=self._load_model, daemon=True).start()

    def _load_model(self):
        try:
            from ultralytics import YOLO
            print("Cargando YOLOv8n-COCO para detección de intrusión...")
            self.model  = YOLO('yolov8n.pt')   # auto-descarga oficial Ultralytics
            self.ready  = True
            self.status = "ready"
            print("✓ Detector de intrusión listo.")
        except Exception as e:
            self.status = f"error: {e}"
            print(f"⚠ Detector intrusión no disponible. ({e})")

    def detect(self, frame):
        if not (self.ready and self.model):
            return False, [], frame.copy()
        p = get_model_params("intrusion")
        results = self.model(frame, verbose=False,
                             conf=p.get("conf", 0.45), imgsz=p.get("imgsz", 416),
                             classes=[0])   # solo persona (clase 0 COCO)
        boxes = []; out = frame.copy()
        h_frame, w_frame = frame.shape[:2]
        min_area = (w_frame * h_frame) * 0.004   # persona debe ocupar ≥ 0.4% del frame
        min_px   = 40                              # mínimo 40px por lado
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                bw, bh = x2 - x1, y2 - y1
                # ── Filtro 1: tamaño mínimo ──────────────────────────────
                if bw * bh < min_area or bw < min_px or bh < min_px:
                    continue
                # ── Filtro 2: proporción de silueta humana ───────────────
                # Una persona de pie: alto ≥ ancho. Máx ratio w/h = 2.5
                if bh > 0 and (bw / bh) > 2.5:
                    continue
                boxes.append((x1,y1,bw,bh,conf,'persona'))
                cv2.rectangle(out,(x1,y1),(x2,y2),(0,140,255),2)
                cv2.putText(out, f"persona {conf:.0%}", (x1,y1-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,165,255), 2)
        return len(boxes) > 0, boxes, out


# ── Detector de rostros para excluir falsos positivos ────────────────────────
_face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def boxes_overlap(b1, b2):
    """True si dos rectángulos se solapan."""
    x1a, y1a, wa, ha = b1
    x1b, y1b, wb, hb = b2
    return not (x1a + wa < x1b or x1b + wb < x1a or
                y1a + ha < y1b or y1b + hb < y1a)

def filter_face_regions(frame, fire_boxes):
    """Elimina cajas de fuego que solapan con rostros detectados."""
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = _face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    if len(faces) == 0:
        return fire_boxes
    filtered = []
    for box in fire_boxes:
        x, y, w, h = box[0], box[1], box[2], box[3]
        # Ampliar un poco el área de exclusión del rostro (150%)
        overlaps = any(
            boxes_overlap((x, y, w, h),
                          (fx - fw//4, fy - fh//4, fw + fw//2, fh + fh//2))
            for (fx, fy, fw, fh) in faces
        )
        if not overlaps:
            filtered.append(box)
    return filtered


# Instancias globales de detectores
fire_detector      = FireDetector()
ppe_detector       = PPEDetector()
smoke_detector     = SmokeDetector()
fall_detector      = FallDetector()
intrusion_detector = IntrusionDetector()

# Historial de alertas (últimas 50)
alert_history = []
alert_lock    = threading.Lock()

def add_alert(cam_id, cam_name, photo_path, alert_type="fire"):
    with alert_lock:
        alert_history.insert(0, {
            "cam_id":     cam_id,
            "cam_name":   cam_name,
            "photo":      photo_path,
            "alert_type": alert_type,
            "timestamp":  datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })
        if len(alert_history) > 50:
            alert_history.pop()


# ── URLs RTSP por tipo ────────────────────────────────────────────────────────
def build_source(cam):
    t  = cam.get("type", "hikvision")
    ip = cam.get("ip", "")
    p  = cam.get("port", 554)
    u  = cam.get("user", "admin")
    pw = cam.get("password", "")
    if t == "webcam":
        return int(cam.get("device_index", 0))
    elif t == "video":
        return cam.get("video_path", "")
    elif t == "ezviz":
        return f"rtsp://{u}:{pw}@{ip}:{p}/h264/ch1/main/av_stream"
    elif t == "hikvision":
        return f"rtsp://{u}:{pw}@{ip}:{p}/Streaming/Channels/101"
    elif t == "dahua":
        return f"rtsp://{u}:{pw}@{ip}:{p}/cam/realmonitor?channel=1&subtype=0"
    elif t == "custom":
        return cam.get("custom_url", "")
    return f"rtsp://{u}:{pw}@{ip}:{p}/"


# ── Stream por cámara ─────────────────────────────────────────────────────────
class CameraStream:
    def __init__(self, cam_id, config):
        self.cam_id        = cam_id
        self.config        = config
        self.frame         = None
        self.running            = False
        self.status             = "connecting"
        self.fire_detected      = False
        self.ppe_violation      = False
        self.smoke_detected     = False
        self.fall_detected      = False
        self.intrusion_detected = False
        self.detection_mode     = config.get("detection_mode", "none")
        self.lock          = threading.Lock()
        # cooldown de correos por tipo de alerta
        self._last_email_times  = {}   # {alert_type: timestamp}
        # grabación automática
        self._writer            = None
        self._last_fire_time    = 0
        self._record_stop_delay = 15   # seg después de última detección
        self._frame_count       = 0
        _gp = get_model_params("general")
        self._detect_every      = int(_gp.get("detect_every", 3))
        # anti falsos positivos
        self._consec_fire       = 0    # frames consecutivos con fuego
        self._consec_needed     = int(_gp.get("consec_needed", 3))
        # buffer para detección de parpadeo (flicker)
        self._flicker_buffer    = []   # últimos N frames en escala de grises
        self._flicker_size      = 6    # cuántos frames guardar
        self._flicker_threshold = 3.0  # std dev mínima (antes 8.0 — muy estricto para video)

    def start(self):
        self.running = True
        threading.Thread(target=self._capture, daemon=True).start()

    def stop(self):
        self.running = False
        if self._writer:
            self._writer.release()

    def _capture(self):
        source = build_source(self.config)
        while self.running:
            self.status = "connecting"
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                self.status = "offline"
                time.sleep(3)
                continue

            fps    = cap.get(cv2.CAP_PROP_FPS) or 15
            w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.status = "online"
            fails  = 0

            is_video_file = self.config.get("type") == "video"
            # Limitar a ~12 fps para cámaras IP y no saturarlas
            _min_frame_gap = 0 if is_video_file else (1.0 / 12.0)
            _last_frame_t  = 0.0

            while self.running:
                # Throttle: evitar leer más rápido de lo necesario
                now_t = time.time()
                if _min_frame_gap and (now_t - _last_frame_t) < _min_frame_gap:
                    time.sleep(_min_frame_gap - (now_t - _last_frame_t))
                _last_frame_t = time.time()

                ret, frame = cap.read()
                if not ret:
                    if is_video_file:
                        # Reiniciar el video al principio (loop)
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        time.sleep(0.05)
                        continue
                    fails += 1
                    if fails > 10:
                        break
                    time.sleep(0.1)
                    continue
                fails = 0

                # Redimensionar
                if w > 640:
                    scale = 640 / w
                    frame = cv2.resize(frame, (640, int(h * scale)))

                # Actualizar buffer de parpadeo
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                self._flicker_buffer.append(gray)
                if len(self._flicker_buffer) > self._flicker_size:
                    self._flicker_buffer.pop(0)

                self._frame_count += 1
                display_frame = frame.copy()

                # ── Detección IA (cada N frames) ──────────────────────────
                if self._frame_count % self._detect_every == 0:
                    active = MODE_ACTIVE.get(
                        self.config.get("detection_mode", "none"), frozenset())

                    # ── Fuego ─────────────────────────────────────────────
                    if 'fire' in active:
                        detected, boxes, annotated = fire_detector.detect(frame)
                        boxes = filter_face_regions(frame, boxes)
                        # Filtro de parpadeo solo para cámaras en vivo (no video archivo)
                        is_video_src = self.config.get("type") == "video"
                        if boxes and not is_video_src and len(self._flicker_buffer) >= self._flicker_size:
                            boxes = [b for b in boxes if self._region_flickers(b)]
                        detected = len(boxes) > 0
                        if detected:
                            display_frame = annotated
                            self._consec_fire += 1
                            if self._consec_fire >= self._consec_needed:
                                if not self.fire_detected:
                                    self._on_fire_start(frame)
                                self.fire_detected   = True
                                self._last_fire_time = time.time()
                        else:
                            self._consec_fire  = 0
                            self.fire_detected = False
                    else:
                        self.fire_detected = False

                    # ── Humo ──────────────────────────────────────────────
                    if 'smoke' in active:
                        detected, _, ann = smoke_detector.detect(frame)
                        if detected:
                            display_frame = ann
                            if not self.smoke_detected:
                                self._on_smoke_detected(frame)
                            self.smoke_detected = True
                        else:
                            self.smoke_detected = False
                    else:
                        self.smoke_detected = False

                    # ── EPP ───────────────────────────────────────────────
                    if 'ppe' in active:
                        violation, _, ppe_frame = ppe_detector.detect(frame)
                        if violation:
                            display_frame = ppe_frame
                            if not self.ppe_violation:
                                self._on_ppe_violation(frame)
                            self.ppe_violation = True
                        else:
                            self.ppe_violation = False
                    else:
                        self.ppe_violation = False

                    # ── Caídas ────────────────────────────────────────────
                    if 'fall' in active:
                        fall, _, fall_frame = fall_detector.detect(frame)
                        if fall:
                            display_frame = fall_frame
                            if not self.fall_detected:
                                self._on_fall_detected(frame)
                            self.fall_detected = True
                        else:
                            self.fall_detected = False
                    else:
                        self.fall_detected = False

                    # ── Intrusión ─────────────────────────────────────────
                    if 'intrusion' in active:
                        intruded, _, int_frame = intrusion_detector.detect(frame)
                        if intruded:
                            display_frame = int_frame
                            # Solo disparar alerta si estamos dentro del horario
                            if self._in_schedule():
                                if not self.intrusion_detected:
                                    self._on_intrusion_detected(frame)
                                self.intrusion_detected = True
                            else:
                                # Fuera de horario: mostrar boxes pero sin alerta
                                self.intrusion_detected = False
                        else:
                            self.intrusion_detected = False
                    else:
                        self.intrusion_detected = False

                # ── Overlays de alerta sobre el frame ─────────────────────
                if self.fire_detected:
                    self._draw_fire_overlay(display_frame)
                    self._write_recording(display_frame, fps, w, h)
                if self.smoke_detected:
                    self._draw_smoke_overlay(display_frame)
                if self.ppe_violation:
                    self._draw_ppe_overlay(display_frame)
                if self.fall_detected:
                    self._draw_fall_overlay(display_frame)
                if self.intrusion_detected:
                    self._draw_intrusion_overlay(display_frame)
                # Detener grabación si pasó el delay
                if self._writer and not self.fire_detected and \
                        time.time() - self._last_fire_time > self._record_stop_delay:
                    self._writer.release()
                    self._writer = None

                with self.lock:
                    self.frame = display_frame

            cap.release()
            self.status = "offline"
            if self._writer:
                self._writer.release()
                self._writer = None
            time.sleep(3)

    def _region_flickers(self, box):
        """True si la región del box parpadea como fuego entre frames."""
        import numpy as np
        x, y, w, h = box[0], box[1], box[2], box[3]
        means = []
        for g in self._flicker_buffer:
            roi = g[max(0,y):y+h, max(0,x):x+w]
            if roi.size > 0:
                means.append(float(np.mean(roi)))
        if len(means) < 3:
            return True  # sin suficientes frames, no filtrar
        return float(np.std(means)) >= self._flicker_threshold

    def _in_schedule(self) -> bool:
        """Devuelve True si la hora actual está dentro del horario configurado para intrusión."""
        if not self.config.get("schedule_enabled"):
            return True   # sin horario → siempre activo
        try:
            now       = datetime.datetime.now().time()
            start_str = self.config.get("schedule_start", "00:00")
            end_str   = self.config.get("schedule_end",   "23:59")
            h1, m1    = map(int, start_str.split(":"))
            h2, m2    = map(int, end_str.split(":"))
            start     = datetime.time(h1, m1)
            end       = datetime.time(h2, m2)
            if start <= end:
                return start <= now <= end
            else:           # cruza medianoche, ej. 22:00 – 06:00
                return now >= start or now <= end
        except Exception:
            return True

    def _can_send_email(self, alert_type: str) -> bool:
        """Devuelve True si ha pasado suficiente tiempo desde el último correo de este tipo."""
        interval_min = int(self.config.get("alert_interval", 15))  # minutos
        interval_sec = max(5, interval_min) * 60
        last = self._last_email_times.get(alert_type, 0)
        if time.time() - last >= interval_sec:
            self._last_email_times[alert_type] = time.time()
            return True
        return False

    def _on_fire_start(self, frame):
        ts        = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        name      = self.config.get("name", self.cam_id)
        fname     = f"fire_photos/fuego_{name}_{ts}.jpg"
        recipient = self.config.get("alert_email", "")
        cv2.imwrite(fname, frame)
        add_alert(self.cam_id, name, fname, alert_type="fire")
        print(f"🔥 FUEGO detectado en [{name}] — foto: {fname}")
        if recipient and self._can_send_email("fire"):
            send_alert_email(name, "fire", fname, recipient)
        fracttal_sender.send_alarm("fire")
        send_whatsapp_alert(name, "fire")

    def _on_ppe_violation(self, frame):
        ts        = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        name      = self.config.get("name", self.cam_id)
        fname     = f"fire_photos/epp_{name}_{ts}.jpg"
        recipient = self.config.get("alert_email", "")
        cv2.imwrite(fname, frame)
        add_alert(self.cam_id, name, fname, alert_type="ppe")
        print(f"🦺 Violación EPP en [{name}] — foto: {fname}")
        if recipient and self._can_send_email("ppe"):
            send_alert_email(name, "ppe", fname, recipient)
        fracttal_sender.send_alarm("ppe")
        send_whatsapp_alert(name, "ppe")

    def _on_smoke_detected(self, frame):
        ts        = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        name      = self.config.get("name", self.cam_id)
        fname     = f"fire_photos/humo_{name}_{ts}.jpg"
        recipient = self.config.get("alert_email", "")
        cv2.imwrite(fname, frame)
        add_alert(self.cam_id, name, fname, alert_type="smoke")
        print(f"💨 Humo detectado en [{name}] — foto: {fname}")
        if recipient and self._can_send_email("smoke"):
            send_alert_email(name, "smoke", fname, recipient)
        fracttal_sender.send_alarm("smoke")
        send_whatsapp_alert(name, "smoke")

    def _on_fall_detected(self, frame):
        ts        = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        name      = self.config.get("name", self.cam_id)
        fname     = f"fire_photos/caida_{name}_{ts}.jpg"
        recipient = self.config.get("alert_email", "")
        cv2.imwrite(fname, frame)
        add_alert(self.cam_id, name, fname, alert_type="fall")
        print(f"🚨 Caída detectada en [{name}] — foto: {fname}")
        if recipient and self._can_send_email("fall"):
            send_alert_email(name, "fall", fname, recipient)
        fracttal_sender.send_alarm("fall")
        send_whatsapp_alert(name, "fall")

    def _on_intrusion_detected(self, frame):
        ts        = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        name      = self.config.get("name", self.cam_id)
        fname     = f"fire_photos/intrusion_{name}_{ts}.jpg"
        recipient = self.config.get("alert_email", "")
        cv2.imwrite(fname, frame)
        add_alert(self.cam_id, name, fname, alert_type="intrusion")
        print(f"🚷 Intrusión detectada en [{name}] — foto: {fname}")
        if recipient and self._can_send_email("intrusion"):
            send_alert_email(name, "intrusion", fname, recipient)
        fracttal_sender.send_alarm("intrusion")
        send_whatsapp_alert(name, "intrusion")

    def _draw_fire_overlay(self, frame):
        blink = int(time.time() * 3) % 2 == 0
        color = (0, 0, 255) if blink else (0, 100, 255)
        h, w  = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w-1, h-1), color, 6)
        cv2.putText(frame, "FUEGO DETECTADO", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    def _draw_ppe_overlay(self, frame):
        blink = int(time.time() * 2) % 2 == 0
        color = (0, 100, 255) if blink else (0, 50, 200)
        h, w  = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w-1, h-1), color, 6)
        cv2.putText(frame, "SIN CASCO / CHALECO", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

    def _draw_smoke_overlay(self, frame):
        blink = int(time.time() * 2) % 2 == 0
        color = (180, 180, 180) if blink else (120, 120, 120)
        h, w  = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w-1, h-1), color, 6)
        cv2.putText(frame, "HUMO DETECTADO", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    def _draw_fall_overlay(self, frame):
        blink = int(time.time() * 3) % 2 == 0
        color = (200, 0, 200) if blink else (140, 0, 140)
        h, w  = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w-1, h-1), color, 6)
        cv2.putText(frame, "CAIDA DETECTADA", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    def _draw_intrusion_overlay(self, frame):
        blink = int(time.time() * 2) % 2 == 0
        color = (0, 165, 255) if blink else (0, 100, 200)
        h, w  = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w-1, h-1), color, 6)
        cv2.putText(frame, "PERSONA DETECTADA", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    def _write_recording(self, frame, fps, w, h):
        if self._writer is None:
            ts    = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            name  = self.config.get("name", self.cam_id)
            path  = f"fire_recordings/fuego_{name}_{ts}.avi"
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            self._writer = cv2.VideoWriter(path, fourcc, max(fps, 10), (frame.shape[1], frame.shape[0]))
            print(f"🎥 Grabando en: {path}")
        self._writer.write(frame)

    def get_jpeg(self):
        with self.lock:
            if self.frame is None:
                return None
            _, buf = cv2.imencode(".jpg", self.frame, [cv2.IMWRITE_JPEG_QUALITY, 72])
            return buf.tobytes()


# ── Gestor global ─────────────────────────────────────────────────────────────
streams: dict[str, CameraStream] = {}
cameras_config: dict = load_config()

def start_stream(cam_id):
    if cam_id in cameras_config:
        if cam_id in streams:
            streams[cam_id].stop()
        s = CameraStream(cam_id, cameras_config[cam_id])
        s.start()
        streams[cam_id] = s

for cid in cameras_config:
    start_stream(cid)


# ── MJPEG generator ───────────────────────────────────────────────────────────
def mjpeg_generator(cam_id):
    while True:
        s = streams.get(cam_id)
        if s:
            frame = s.get_jpeg()
            if frame:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            else:
                time.sleep(0.05)
        else:
            time.sleep(0.5)


# ── Rutas API ─────────────────────────────────────────────────────────────────
@app.route("/login", methods=["GET", "POST"])
def login():
    error = ""
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        if check_credentials(username, password):
            session["logged_in"] = True
            session["username"]  = username
            return redirect("/")
        error = "Usuario o contraseña incorrectos"
    return render_template_string(LOGIN_TEMPLATE, error=error)

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")

@app.route("/api/auth/change-password", methods=["POST"])
@login_required
def change_password():
    data        = request.json or {}
    current_pw  = data.get("current_password", "")
    new_pw      = data.get("new_password", "")
    username    = session.get("username", "admin")
    if not check_credentials(username, current_pw):
        return jsonify({"error": "Contraseña actual incorrecta"}), 400
    if len(new_pw) < 6:
        return jsonify({"error": "La nueva contraseña debe tener al menos 6 caracteres"}), 400
    users = load_users()
    users[username] = _hash(new_pw)
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)
    return jsonify({"status": "ok"})

@app.route("/")
@login_required
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route("/stream/<cam_id>")
@login_required
def video_feed(cam_id):
    return Response(mjpeg_generator(cam_id),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/cameras", methods=["GET"])
@login_required
def get_cameras():
    result = {}
    for cid, cfg in cameras_config.items():
        s = streams.get(cid)
        result[cid] = {
            **cfg,
            "status":             s.status             if s else "offline",
            "fire_detected":      s.fire_detected       if s else False,
            "ppe_violation":      s.ppe_violation       if s else False,
            "smoke_detected":     s.smoke_detected      if s else False,
            "fall_detected":      s.fall_detected       if s else False,
            "intrusion_detected": s.intrusion_detected  if s else False,
        }
    return jsonify(result)

@app.route("/api/upload_video", methods=["POST"])
@login_required
def upload_video():
    """Recibe un archivo de video y lo guarda en video_uploads/."""
    if "file" not in request.files:
        return jsonify({"error": "no file"}), 400
    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "filename vacío"}), 400
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in VIDEO_EXTS:
        return jsonify({"error": f"Formato no soportado ({ext}). Usa: {', '.join(VIDEO_EXTS)}"}), 400
    safe = f.filename.replace(" ", "_").replace("/", "_").replace("..", "_")
    dest = os.path.join(VIDEO_UPLOADS_DIR, safe)
    f.save(dest)
    return jsonify({"path": dest, "filename": safe})


@app.route("/api/cameras", methods=["POST"])
@login_required
def add_camera():
    data   = request.json
    cam_id = str(uuid.uuid4())[:8]
    cameras_config[cam_id] = data
    save_config(cameras_config)
    start_stream(cam_id)
    return jsonify({"id": cam_id})

@app.route("/api/cameras/<cam_id>", methods=["PUT"])
@login_required
def update_camera(cam_id):
    if cam_id not in cameras_config:
        return jsonify({"error": "not found"}), 404
    cameras_config[cam_id] = request.json
    save_config(cameras_config)
    start_stream(cam_id)
    return jsonify({"status": "ok"})

@app.route("/api/cameras/<cam_id>", methods=["DELETE"])
@login_required
def delete_camera(cam_id):
    if cam_id in streams:
        streams[cam_id].stop()
        del streams[cam_id]
    cameras_config.pop(cam_id, None)
    save_config(cameras_config)
    return jsonify({"status": "ok"})

@app.route("/api/cameras/<cam_id>/status")
@login_required
def camera_status(cam_id):
    s = streams.get(cam_id)
    return jsonify({
        "status":             s.status             if s else "offline",
        "fire_detected":      s.fire_detected       if s else False,
        "ppe_violation":      s.ppe_violation       if s else False,
        "smoke_detected":     s.smoke_detected      if s else False,
        "fall_detected":      s.fall_detected       if s else False,
        "intrusion_detected": s.intrusion_detected  if s else False,
    })

@app.route("/api/alerts")
@login_required
def get_alerts():
    with alert_lock:
        return jsonify(alert_history[:20])

@app.route("/api/detector/status")
@login_required
def detector_status():
    return jsonify({
        "fire_status":      fire_detector.status,
        "fire_ready":       fire_detector.ready,
        "ppe_status":       ppe_detector.status,
        "ppe_ready":        ppe_detector.ready,
        "smoke_status":     smoke_detector.status,
        "smoke_ready":      smoke_detector.ready,
        "fall_status":      fall_detector.status,
        "fall_ready":       fall_detector.ready,
        "intrusion_status": intrusion_detector.status,
        "intrusion_ready":  intrusion_detector.ready,
    })

@app.route("/api/smtp", methods=["GET"])
@login_required
def get_smtp():
    cfg = load_smtp()
    # No exponer la contraseña completa al frontend
    safe = {**cfg, "password": "●" * len(cfg.get("password", "")) if cfg.get("password") else ""}
    return jsonify(safe)

@app.route("/api/smtp", methods=["POST"])
@login_required
def set_smtp():
    data = request.json
    cfg  = load_smtp()
    for key in ("host", "port", "user", "use_tls", "enabled"):
        if key in data:
            cfg[key] = data[key]
    # Solo actualizar contraseña si se envió una real (no la de puntos)
    if data.get("password") and not all(c == "●" for c in data["password"]):
        cfg["password"] = data["password"]
    save_smtp(cfg)
    return jsonify({"status": "ok"})

@app.route("/api/smtp/test", methods=["POST"])
@login_required
def test_smtp():
    """Envía un correo de prueba al destinatario indicado."""
    data      = request.json or {}
    recipient = data.get("recipient", "")
    if not recipient:
        return jsonify({"error": "Falta el correo de destino"}), 400
    smtp = load_smtp()
    if not smtp.get("user") or not smtp.get("password"):
        return jsonify({"error": "Configura primero el usuario y contraseña SMTP"}), 400
    # Enviar en background
    def _test():
        try:
            msg = EmailMessage()
            msg["Subject"] = "✅ Prueba de correo — Camera Manager"
            msg["From"]    = smtp["user"]
            msg["To"]      = recipient
            msg.set_content(
                "Este es un correo de prueba del sistema Camera Manager.\n\n"
                "Si lo recibes, la configuración SMTP es correcta.\n\n— Camera Manager"
            )
            port = int(smtp.get("port", 587))
            host = smtp.get("host", "smtp.gmail.com")
            if smtp.get("use_tls", True):
                context = ssl.create_default_context()
                with smtplib.SMTP(host, port) as server:
                    server.ehlo(); server.starttls(context=context)
                    server.login(smtp["user"], smtp["password"])
                    server.send_message(msg)
            else:
                with smtplib.SMTP_SSL(host, port) as server:
                    server.login(smtp["user"], smtp["password"])
                    server.send_message(msg)
            print(f"✉ Correo de prueba enviado a {recipient}")
        except Exception as e:
            print(f"⚠ Error en correo de prueba: {e}")
    threading.Thread(target=_test, daemon=True).start()
    return jsonify({"status": "sending"})

@app.route("/api/whatsapp", methods=["GET"])
@login_required
def get_whatsapp():
    return jsonify(load_whatsapp())

@app.route("/api/whatsapp", methods=["POST"])
@login_required
def set_whatsapp():
    data = request.json
    cfg  = load_whatsapp()
    for key in ("enabled", "phone", "apikey", "cooldown"):
        if key in data:
            cfg[key] = data[key]
    save_whatsapp(cfg)
    return jsonify({"status": "ok"})

@app.route("/api/whatsapp/test", methods=["POST"])
@login_required
def test_whatsapp():
    cfg = load_whatsapp()
    if not cfg.get("phone") or not cfg.get("apikey"):
        return jsonify({"ok": False, "message": "Falta teléfono o API key"}), 400
    text = urllib.parse.quote("✅ Prueba desde SecureVision — conexión WhatsApp OK")
    url  = (f"https://api.callmebot.com/whatsapp.php"
            f"?phone={cfg['phone']}&text={text}&apikey={cfg['apikey']}")
    try:
        r = _requests.get(url, timeout=10)
        ok = r.status_code < 300
        return jsonify({"ok": ok, "message": f"HTTP {r.status_code} — {r.text[:120]}"})
    except Exception as e:
        return jsonify({"ok": False, "message": str(e)})


@app.route("/api/fracttal", methods=["GET"])
@login_required
def get_fracttal():
    cfg  = load_fracttal()
    safe = {**cfg, "password": "●" * len(cfg.get("password", "")) if cfg.get("password") else ""}
    safe["last_status"] = fracttal_sender.last_status
    return jsonify(safe)

@app.route("/api/fracttal", methods=["POST"])
@login_required
def set_fracttal():
    data = request.json
    cfg  = load_fracttal()
    for key in ("enabled", "api_url", "user", "mac", "uid", "alarm_cooldown", "normal_interval"):
        if key in data:
            cfg[key] = data[key]
    # Solo actualizar contraseña si no es la de puntos
    if data.get("password") and not all(c == "●" for c in data["password"]):
        cfg["password"] = data["password"]
    save_fracttal(cfg)
    return jsonify({"status": "ok"})

@app.route("/api/fracttal/test", methods=["POST"])
@login_required
def test_fracttal_api():
    result = fracttal_sender.test()
    return jsonify(result)


@app.route("/api/model-params", methods=["GET"])
@login_required
def get_model_params_api():
    return jsonify(load_model_params())

@app.route("/api/model-params", methods=["POST"])
@login_required
def set_model_params_api():
    data = request.get_json(force=True) or {}
    # Validar y sanear valores
    merged = load_model_params()
    for det in ("fire", "smoke", "ppe", "fall", "intrusion"):
        if det in data:
            merged[det]["conf"]  = max(0.05, min(0.95, float(data[det].get("conf",  merged[det]["conf"]))))
            merged[det]["imgsz"] = int(data[det].get("imgsz", merged[det]["imgsz"]))
    if "general" in data:
        merged["general"]["consec_needed"] = max(1, int(data["general"].get("consec_needed", 3)))
        merged["general"]["detect_every"]  = max(1, int(data["general"].get("detect_every",  3)))
        # Actualizar streams en vivo
        for cs in streams.values():
            cs._consec_needed = merged["general"]["consec_needed"]
            cs._detect_every  = merged["general"]["detect_every"]
    save_model_params(merged)
    return jsonify({"ok": True, "params": merged})


@app.route("/api/webcams")
@login_required
def list_webcams():
    available = []
    for i in range(5):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available.append(i)
            cap.release()
    return jsonify({"webcams": available})


# ── HTML Login ────────────────────────────────────────────────────────────────
LOGIN_TEMPLATE = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>SecureVision — Iniciar sesión</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
*{box-sizing:border-box;margin:0;padding:0}
:root{--bg:#0b0e14;--bg1:#0f1318;--bg2:#141920;--bg3:#1a2030;
  --b:rgba(255,255,255,.06);--b2:rgba(255,255,255,.10);--b3:rgba(255,255,255,.16);
  --t1:#eef1f7;--t2:#8a95a8;--t3:#4e5a6e;--blue:#2563eb;--blue2:#1d4ed8;
  --red:#dc2626;--redfg:#fca5a5;--r:6px}
html,body{height:100%;background:var(--bg);font-family:'Inter',system-ui,sans-serif;color:var(--t1)}
body{display:flex;align-items:center;justify-content:center;padding:16px}
.login-card{
  width:100%;max-width:380px;
  background:var(--bg1);border:1px solid var(--b2);border-radius:10px;
  padding:36px 32px;box-shadow:0 20px 60px rgba(0,0,0,.5);
}
.logo{display:flex;align-items:center;gap:10px;margin-bottom:28px;justify-content:center}
.logo-mark{width:36px;height:36px;border-radius:7px;background:var(--blue);
  display:flex;align-items:center;justify-content:center}
.logo-name{font-size:1.1rem;font-weight:700;letter-spacing:-.3px}
h1{font-size:.95rem;font-weight:600;color:var(--t1);margin-bottom:4px;text-align:center}
.sub{font-size:.75rem;color:var(--t3);text-align:center;margin-bottom:24px}
.fg{margin-bottom:14px}
label{display:block;font-size:.73rem;font-weight:500;color:var(--t2);margin-bottom:4px}
input[type=text],input[type=password]{
  width:100%;padding:9px 12px;
  background:var(--bg2);border:1px solid var(--b2);border-radius:5px;
  color:var(--t1);font-size:.85rem;font-family:inherit;
  transition:border-color .15s;
}
input:focus{outline:none;border-color:var(--blue);box-shadow:0 0 0 2px rgba(37,99,235,.15)}
input::placeholder{color:var(--t3)}
.btn-login{
  width:100%;padding:9px;border:none;border-radius:5px;
  background:var(--blue);color:#fff;font-family:inherit;
  font-size:.85rem;font-weight:600;cursor:pointer;margin-top:6px;
  transition:background .15s;
}
.btn-login:hover{background:var(--blue2)}
.error{
  background:rgba(220,38,38,.1);border:1px solid rgba(220,38,38,.25);
  color:var(--redfg);border-radius:5px;padding:8px 12px;
  font-size:.75rem;margin-bottom:14px;
}
</style>
</head>
<body>
<div class="login-card">
  <div class="logo">
    <div class="logo-mark">
      <svg width="18" height="18" viewBox="0 0 16 16" fill="none">
        <circle cx="8" cy="8" r="3" fill="white" opacity=".9"/>
        <circle cx="8" cy="8" r="6.5" stroke="white" stroke-width="1.2" opacity=".5"/>
      </svg>
    </div>
    <span class="logo-name">SecureVision</span>
  </div>
  <h1>Iniciar sesión</h1>
  <p class="sub">Security Operations Center</p>
  {% if error %}
  <div class="error">{{ error }}</div>
  {% endif %}
  <form method="POST">
    <div class="fg">
      <label>Usuario</label>
      <input type="text" name="username" placeholder="admin" autofocus autocomplete="username">
    </div>
    <div class="fg">
      <label>Contraseña</label>
      <input type="password" name="password" placeholder="••••••••" autocomplete="current-password">
    </div>
    <button type="submit" class="btn-login">Entrar</button>
  </form>
</div>
</body>
</html>
"""

# ── HTML Frontend ─────────────────────────────────────────────────────────────
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>SecureVision — Security Operations</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

*{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:     #0b0e14;
  --bg1:    #0f1318;
  --bg2:    #141920;
  --bg3:    #1a2030;
  --b:      rgba(255,255,255,.06);
  --b2:     rgba(255,255,255,.10);
  --b3:     rgba(255,255,255,.16);
  --t1:     #eef1f7;
  --t2:     #8a95a8;
  --t3:     #4e5a6e;
  --t4:     #2b3445;
  --blue:      #2563eb;
  --blue2:     #1d4ed8;
  --bluefg:    #93c5fd;
  --green:     #059669;
  --greenfg:   #6ee7b7;
  --red:       #dc2626;
  --redfg:     #fca5a5;
  --amber:     #d97706;
  --amberfg:   #fcd34d;
  --gray:      #4b5563;
  --grayfg:    #d1d5db;
  --purple:    #7c3aed;
  --purplefg:  #c4b5fd;
  --orange:    #ea580c;
  --orangefg:  #fdba74;
  --r:         6px;
  --sidebar:   220px;
}
html,body{height:100%;overflow:hidden}
body{
  background:var(--bg);color:var(--t1);
  font-family:'Inter',system-ui,sans-serif;
  display:flex;flex-direction:column;
}
::-webkit-scrollbar{width:4px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:var(--b3);border-radius:2px}

/* ─── TOP HEADER ─────────────────────────── */
.topbar{
  height:52px;flex-shrink:0;
  display:flex;align-items:center;justify-content:space-between;
  padding:0 20px;
  background:var(--bg1);
  border-bottom:1px solid var(--b);
}
.tb-left{display:flex;align-items:center;gap:16px}
.brand{display:flex;align-items:center;gap:10px}
.brand-mark{
  width:28px;height:28px;border-radius:5px;
  background:var(--blue);
  display:flex;align-items:center;justify-content:center;flex-shrink:0;
}
.brand-mark svg{display:block}
.brand-name{font-size:.85rem;font-weight:700;color:var(--t1);letter-spacing:-.2px}
.brand-sep{width:1px;height:16px;background:var(--b2)}
.brand-module{font-size:.75rem;color:var(--t3);letter-spacing:.1px}

.tb-center{display:flex;align-items:center;gap:4px;flex-wrap:wrap;flex:1;justify-content:center;padding:0 12px;min-width:0}
.ai-tag{
  display:inline-flex;align-items:center;gap:5px;
  padding:3px 8px;border-radius:4px;font-size:.65rem;font-weight:500;
  background:var(--bg3);border:1px solid var(--b);color:var(--t3);
  letter-spacing:.1px;transition:all .2s;white-space:nowrap;
}
.ai-tag .dot{
  width:5px;height:5px;border-radius:50%;
  background:var(--t4);flex-shrink:0;transition:all .2s;
}
.ai-tag.ready{color:var(--greenfg);border-color:rgba(5,150,105,.25)}
.ai-tag.ready .dot{background:var(--green);box-shadow:0 0 5px var(--green)}
.ai-tag.loading .dot{background:var(--amberfg);animation:dotpulse 1s ease infinite}
.ai-tag.loading{color:var(--amberfg);border-color:rgba(217,119,6,.2)}
.ai-tag.error{color:var(--redfg);border-color:rgba(220,38,38,.25)}
@keyframes dotpulse{0%,100%{opacity:1}50%{opacity:.2}}

.tb-right{display:flex;align-items:center;gap:6px}
.tbtn{
  height:30px;padding:0 12px;border-radius:4px;
  border:1px solid var(--b2);background:transparent;
  color:var(--t2);font-family:inherit;font-size:.72rem;font-weight:500;
  cursor:pointer;display:inline-flex;align-items:center;gap:6px;
  transition:all .15s;white-space:nowrap;
}
.tbtn:hover{background:var(--bg3);border-color:var(--b3);color:var(--t1)}
.tbtn.smtp-active{color:var(--greenfg);border-color:rgba(5,150,105,.3);
  background:rgba(5,150,105,.06)}
.tbtn svg{flex-shrink:0}
.sdot{width:5px;height:5px;border-radius:50%;background:var(--t4);flex-shrink:0;transition:all .2s}
.tbtn.smtp-active .sdot{background:var(--green);box-shadow:0 0 4px var(--green)}
.icon-tbtn{
  width:30px;height:30px;border-radius:4px;
  border:1px solid var(--b2);background:transparent;
  color:var(--t2);cursor:pointer;
  display:flex;align-items:center;justify-content:center;
  transition:all .15s;position:relative;
}
.icon-tbtn:hover{background:var(--bg3);border-color:var(--b3);color:var(--t1)}
.notif-pip{
  position:absolute;top:3px;right:3px;
  width:7px;height:7px;border-radius:50%;
  background:var(--red);border:2px solid var(--bg1);
  display:none;animation:pip .9s ease infinite;
}
@keyframes pip{0%,100%{transform:scale(1)}50%{transform:scale(1.4)}}

/* ─── LAYOUT ─────────────────────────────── */
.layout{display:flex;flex:1;overflow:hidden}

/* ─── SIDEBAR ────────────────────────────── */
.sidebar{
  width:var(--sidebar);flex-shrink:0;
  background:var(--bg1);border-right:1px solid var(--b);
  display:flex;flex-direction:column;overflow-y:auto;
}
.sb-section{padding:16px 12px 8px}
.sb-label{
  font-size:.6rem;font-weight:600;color:var(--t4);
  text-transform:uppercase;letter-spacing:.9px;
  padding:0 8px;margin-bottom:4px;
}
.sb-item{
  display:flex;align-items:center;gap:9px;
  padding:7px 10px;border-radius:5px;
  font-size:.78rem;font-weight:500;color:var(--t3);
  cursor:pointer;transition:all .15s;margin-bottom:1px;
  border:1px solid transparent;
}
.sb-item:hover{background:var(--bg2);color:var(--t2);border-color:var(--b)}
.sb-item.active{
  background:rgba(37,99,235,.1);color:var(--bluefg);
  border-color:rgba(37,99,235,.2);
}
.sb-item svg{flex-shrink:0;opacity:.7}
.sb-item.active svg{opacity:1}
.sb-item .sb-badge{
  margin-left:auto;padding:1px 6px;border-radius:10px;
  font-size:.62rem;font-weight:600;
  background:var(--bg3);color:var(--t3);
}
.sb-item.active .sb-badge{background:rgba(37,99,235,.2);color:var(--bluefg)}
.sb-divider{height:1px;background:var(--b);margin:8px 12px}

.sb-bottom{margin-top:auto;padding:12px}
.sb-stat{
  display:flex;align-items:center;justify-content:space-between;
  padding:6px 10px;border-radius:5px;font-size:.72rem;
  background:var(--bg2);border:1px solid var(--b);margin-bottom:6px;
}
.sb-stat-label{color:var(--t3)}
.sb-stat-val{font-weight:600;color:var(--t1)}

/* ─── MAIN CONTENT ──────────────────────── */
.main{flex:1;overflow-y:auto;display:flex;flex-direction:column}

/* ─── PAGE HEADER ───────────────────────── */
.page-hdr{
  padding:16px 20px 14px;flex-shrink:0;
  border-bottom:1px solid var(--b);
  display:flex;align-items:center;justify-content:space-between;
  background:var(--bg1);
}
.page-title{font-size:.88rem;font-weight:600;color:var(--t1)}
.page-sub{font-size:.72rem;color:var(--t3);margin-top:2px}
.page-actions{display:flex;gap:8px}

/* ─── STAT STRIP ────────────────────────── */
.stat-strip{
  display:flex;border-bottom:1px solid var(--b);flex-shrink:0;
}
.stat-cell{
  flex:1;padding:10px 14px;border-right:1px solid var(--b);
  transition:background .15s;min-width:0;
}
.stat-cell:last-child{border-right:none}
.stat-cell:hover{background:var(--bg1)}
.sc-val{font-size:1.4rem;font-weight:700;color:var(--t1);letter-spacing:-.5px;line-height:1}
.sc-label{font-size:.65rem;color:var(--t3);text-transform:uppercase;
  letter-spacing:.5px;margin-top:4px}
.sc-indicator{
  display:inline-flex;align-items:center;gap:4px;
  margin-top:4px;font-size:.65rem;color:var(--t3);
}
.sc-dot{width:5px;height:5px;border-radius:50%;background:var(--t4)}
.sc-dot.g{background:var(--green);box-shadow:0 0 4px var(--green)}
.sc-dot.r{background:var(--red)}
.sc-dot.a{background:var(--amberfg)}

/* ─── GRID ───────────────────────────────── */
.content{padding:16px 20px;flex:1}
.grid{
  display:grid;
  grid-template-columns:repeat(auto-fill,minmax(320px,1fr));
  gap:12px;
}

/* ─── CAMERA CARD ───────────────────────── */
.cam-card{
  background:var(--bg1);border:1px solid var(--b);
  border-radius:var(--r);overflow:hidden;
  transition:border-color .2s,box-shadow .2s;
  position:relative;
}
.cam-card:hover{border-color:var(--b2)}
.cam-card:hover .card-overlay{opacity:1}
.cam-card.fire-alert     {border-color:rgba(220,38,38,.45);box-shadow:0 0 0 1px rgba(220,38,38,.25),0 4px 24px rgba(220,38,38,.15)}
.cam-card.smoke-alert    {border-color:rgba(107,114,128,.5);box-shadow:0 0 0 1px rgba(107,114,128,.3),0 4px 24px rgba(107,114,128,.15)}
.cam-card.ppe-alert      {border-color:rgba(217,119,6,.45);box-shadow:0 0 0 1px rgba(217,119,6,.25),0 4px 24px rgba(217,119,6,.15)}
.cam-card.fall-alert     {border-color:rgba(124,58,237,.5);box-shadow:0 0 0 1px rgba(124,58,237,.3),0 4px 24px rgba(124,58,237,.2)}
.cam-card.intrusion-alert{border-color:rgba(234,88,12,.45);box-shadow:0 0 0 1px rgba(234,88,12,.25),0 4px 24px rgba(234,88,12,.15)}

@keyframes alertpulse-r{0%,100%{box-shadow:0 0 0 1px rgba(220,38,38,.25),0 4px 24px rgba(220,38,38,.1)}50%{box-shadow:0 0 0 1px rgba(220,38,38,.6),0 4px 32px rgba(220,38,38,.3)}}
@keyframes alertpulse-g{0%,100%{box-shadow:0 0 0 1px rgba(107,114,128,.3),0 4px 24px rgba(107,114,128,.1)}50%{box-shadow:0 0 0 1px rgba(107,114,128,.7),0 4px 32px rgba(107,114,128,.3)}}
@keyframes alertpulse-a{0%,100%{box-shadow:0 0 0 1px rgba(217,119,6,.25),0 4px 24px rgba(217,119,6,.1)}50%{box-shadow:0 0 0 1px rgba(217,119,6,.6),0 4px 32px rgba(217,119,6,.3)}}
@keyframes alertpulse-p{0%,100%{box-shadow:0 0 0 1px rgba(124,58,237,.3),0 4px 24px rgba(124,58,237,.1)}50%{box-shadow:0 0 0 1px rgba(124,58,237,.7),0 4px 32px rgba(124,58,237,.3)}}
@keyframes alertpulse-o{0%,100%{box-shadow:0 0 0 1px rgba(234,88,12,.25),0 4px 24px rgba(234,88,12,.1)}50%{box-shadow:0 0 0 1px rgba(234,88,12,.6),0 4px 32px rgba(234,88,12,.3)}}
.cam-card.fire-alert     {animation:alertpulse-r 2s ease infinite}
.cam-card.smoke-alert    {animation:alertpulse-g 2s ease infinite}
.cam-card.ppe-alert      {animation:alertpulse-a 2s ease infinite}
.cam-card.fall-alert     {animation:alertpulse-p 2s ease infinite}
.cam-card.intrusion-alert{animation:alertpulse-o 2s ease infinite}

/* card top strip */
.card-strip{height:2px;background:var(--b)}
.cam-card.fire-alert      .card-strip{background:var(--red)}
.cam-card.smoke-alert     .card-strip{background:var(--gray)}
.cam-card.ppe-alert       .card-strip{background:var(--amber)}
.cam-card.fall-alert      .card-strip{background:var(--purple)}
.cam-card.intrusion-alert .card-strip{background:var(--orange)}

/* card header */
.card-hdr{
  padding:9px 12px;
  display:flex;align-items:center;justify-content:space-between;
  border-bottom:1px solid var(--b);
}
.card-name-group{display:flex;align-items:center;gap:7px;min-width:0;flex:1}
.card-cam-icon{
  width:22px;height:22px;border-radius:4px;flex-shrink:0;
  background:var(--bg3);border:1px solid var(--b2);
  display:flex;align-items:center;justify-content:center;
}
.card-name{
  font-size:.8rem;font-weight:600;color:var(--t1);
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
}
.card-alert-tag{
  display:inline-flex;align-items:center;gap:4px;
  padding:1px 7px;border-radius:3px;font-size:.6rem;font-weight:700;
  text-transform:uppercase;letter-spacing:.4px;flex-shrink:0;
}
.fire-tag     {background:var(--red);   color:#fff;display:none}
.smoke-tag    {background:var(--gray);  color:#fff;display:none}
.ppe-tag      {background:var(--amber); color:#fff;display:none}
.fall-tag     {background:var(--purple);color:#fff;display:none}
.intrusion-tag{background:var(--orange);color:#fff;display:none}
.fire-tag.show,.smoke-tag.show,.ppe-tag.show,.fall-tag.show,.intrusion-tag.show{
  display:inline-flex;animation:tag-blink .5s step-end infinite}
@keyframes tag-blink{0%,100%{opacity:1}50%{opacity:0}}
.card-btns{display:flex;gap:4px;flex-shrink:0;margin-left:8px}
.card-btn{
  width:24px;height:24px;border-radius:4px;
  background:transparent;border:1px solid var(--b);
  color:var(--t4);cursor:pointer;
  display:flex;align-items:center;justify-content:center;
  transition:all .15s;
}
.card-btn:hover{background:var(--bg2);border-color:var(--b2);color:var(--t2)}
.card-btn.del:hover{background:rgba(220,38,38,.12);border-color:rgba(220,38,38,.3);color:var(--redfg)}

/* video */
.card-feed{
  width:100%;aspect-ratio:16/9;
  background:#000;position:relative;overflow:hidden;
}
.card-feed img{width:100%;height:100%;object-fit:cover;display:block}
.no-feed{
  position:absolute;inset:0;display:none;
  flex-direction:column;align-items:center;justify-content:center;gap:8px;
  background:#0a0d14;
}
.no-feed-icon{
  width:40px;height:40px;border-radius:var(--r);
  background:var(--bg3);border:1px solid var(--b2);
  display:flex;align-items:center;justify-content:center;opacity:.5;
}
.no-feed span{font-size:.7rem;color:var(--t4)}

/* overlay on feed (alert state) */
.feed-overlay{
  position:absolute;bottom:0;left:0;right:0;
  padding:6px 10px;font-size:.68rem;font-weight:600;
  text-transform:uppercase;letter-spacing:.5px;
  display:none;align-items:center;gap:6px;
}
.feed-overlay.fire-ov     {background:rgba(220,38,38,.85);color:#fff;display:none}
.feed-overlay.smoke-ov    {background:rgba(75,85,99,.88);color:#fff;display:none}
.feed-overlay.ppe-ov      {background:rgba(180,83,9,.85);color:#fff;display:none}
.feed-overlay.fall-ov     {background:rgba(109,40,217,.85);color:#fff;display:none}
.feed-overlay.intrusion-ov{background:rgba(194,65,12,.85);color:#fff;display:none}
.feed-overlay.active{display:flex}
.ov-dot{
  width:6px;height:6px;border-radius:50%;background:#fff;
  animation:dotpulse .6s ease infinite;
}

/* status pill on feed */
.feed-status{
  position:absolute;top:7px;right:7px;
  display:flex;align-items:center;gap:4px;
  padding:2px 7px;border-radius:3px;
  background:rgba(10,13,20,.8);
  font-size:.62rem;font-weight:500;color:var(--t2);
  border:1px solid rgba(255,255,255,.08);
  pointer-events:none;
}
.fsdot{width:5px;height:5px;border-radius:50%;flex-shrink:0}
.fsdot.on{background:var(--green);box-shadow:0 0 5px var(--green)}
.fsdot.off{background:var(--red)}
.fsdot.wait{background:var(--amberfg);animation:dotpulse 1s ease infinite}

/* card footer */
.card-ftr{
  padding:7px 12px;
  display:flex;align-items:center;justify-content:space-between;
  border-top:1px solid var(--b);
}
.ftr-chips{display:flex;gap:4px;flex-wrap:wrap}
.fchip{
  padding:1px 7px;border-radius:3px;font-size:.62rem;font-weight:500;
  color:var(--t3);background:var(--bg2);border:1px solid var(--b);
  white-space:nowrap;
}
.fchip.mode-fire      {color:rgba(252,165,165,.8);background:rgba(220,38,38,.08);border-color:rgba(220,38,38,.2)}
.fchip.mode-smoke     {color:rgba(209,213,219,.8);background:rgba(75,85,99,.1);border-color:rgba(107,114,128,.25)}
.fchip.mode-ppe       {color:rgba(252,211,77,.8);background:rgba(217,119,6,.08);border-color:rgba(217,119,6,.2)}
.fchip.mode-fall      {color:rgba(196,181,253,.8);background:rgba(124,58,237,.08);border-color:rgba(124,58,237,.2)}
.fchip.mode-intrusion {color:rgba(253,186,116,.8);background:rgba(234,88,12,.08);border-color:rgba(234,88,12,.2)}
.fchip.mode-both      {color:rgba(147,197,253,.8);background:rgba(37,99,235,.08);border-color:rgba(37,99,235,.2)}
.fchip.mode-full      {color:rgba(110,231,183,.8);background:rgba(5,150,105,.08);border-color:rgba(5,150,105,.2)}
.fchip-mail{color:rgba(147,197,253,.7);background:rgba(37,99,235,.07);border-color:rgba(37,99,235,.18)}

/* ─── EMPTY ──────────────────────────────── */
.empty-wrap{
  grid-column:1/-1;
  display:flex;flex-direction:column;align-items:center;
  justify-content:center;padding:80px 20px;gap:14px;
}
.empty-icon{
  width:56px;height:56px;border-radius:var(--r);
  background:var(--bg2);border:1px solid var(--b2);
  display:flex;align-items:center;justify-content:center;
}
.empty-title{font-size:.9rem;font-weight:600;color:var(--t2)}
.empty-sub{font-size:.78rem;color:var(--t3);text-align:center;max-width:280px;line-height:1.6}

/* ─── ALERTS PANEL ───────────────────────── */
.alerts-panel{
  position:fixed;top:52px;right:0;bottom:0;width:320px;
  background:var(--bg1);border-left:1px solid var(--b2);
  transform:translateX(100%);transition:transform .25s cubic-bezier(.4,0,.2,1);
  display:flex;flex-direction:column;z-index:50;
}
.alerts-panel.open{transform:none}
.ap-hdr{
  padding:12px 16px;border-bottom:1px solid var(--b);
  display:flex;align-items:center;justify-content:space-between;
}
.ap-hdr-left{display:flex;align-items:center;gap:8px}
.ap-title{font-size:.78rem;font-weight:600;color:var(--t1)}
.ap-cnt{
  padding:1px 6px;background:rgba(220,38,38,.15);
  color:var(--redfg);border:1px solid rgba(220,38,38,.25);
  border-radius:3px;font-size:.62rem;font-weight:700;display:none;
}
.ap-close{
  width:24px;height:24px;border-radius:4px;
  background:transparent;border:1px solid var(--b);
  color:var(--t3);cursor:pointer;font-size:.75rem;
  display:flex;align-items:center;justify-content:center;transition:all .15s;
}
.ap-close:hover{background:var(--bg2);color:var(--t1)}
.ap-list{flex:1;overflow-y:auto;padding:10px;display:flex;flex-direction:column;gap:6px}
.a-item{
  padding:10px 11px;border-radius:5px;
  background:var(--bg2);border:1px solid var(--b);
  border-left:2px solid var(--red);transition:all .15s;
}
.a-item.ppe{border-left-color:var(--amber)}
.a-item:hover{background:var(--bg3)}
.a-item-top{display:flex;align-items:center;justify-content:space-between;gap:8px}
.a-cam{font-size:.75rem;font-weight:600;color:var(--t1)}
.a-type{
  padding:1px 6px;border-radius:3px;font-size:.58rem;font-weight:700;
  text-transform:uppercase;letter-spacing:.3px;
}
.a-type.fire{background:rgba(220,38,38,.2);color:var(--redfg)}
.a-type.ppe{background:rgba(217,119,6,.2);color:var(--amberfg)}
.a-time{font-size:.65rem;color:var(--t3);margin-top:2px}
.a-path{
  margin-top:6px;padding:3px 7px;
  background:var(--bg);border:1px solid var(--b);border-radius:3px;
  font-size:.62rem;color:var(--t4);word-break:break-all;font-family:monospace;
}
.ap-empty{
  flex:1;display:flex;flex-direction:column;
  align-items:center;justify-content:center;gap:8px;color:var(--t4);
}
.ap-empty-icon{
  width:40px;height:40px;border-radius:var(--r);
  background:var(--bg2);border:1px solid var(--b);
  display:flex;align-items:center;justify-content:center;opacity:.5;
}
.ap-empty-text{font-size:.75rem}

/* ─── TOAST ──────────────────────────────── */
#toast-wrap{
  position:fixed;bottom:20px;right:20px;
  display:flex;flex-direction:column;gap:6px;z-index:200;
  pointer-events:none;
}
.toast{
  display:flex;align-items:flex-start;gap:10px;
  padding:10px 14px;border-radius:6px;
  background:var(--bg2);border:1px solid var(--b3);
  box-shadow:0 4px 16px rgba(0,0,0,.5);
  font-size:.75rem;min-width:240px;max-width:320px;
  animation:tin .2s ease;pointer-events:auto;
}
.toast.out{animation:tout .2s forwards}
.toast.t-fire      {border-left:3px solid var(--red)}
.toast.t-smoke     {border-left:3px solid var(--gray)}
.toast.t-ppe       {border-left:3px solid var(--amber)}
.toast.t-fall      {border-left:3px solid var(--purple)}
.toast.t-intrusion {border-left:3px solid var(--orange)}
.toast.t-ok        {border-left:3px solid var(--green)}
.toast.t-info      {border-left:3px solid var(--blue)}
.toast-ico{
  width:20px;height:20px;border-radius:4px;flex-shrink:0;
  display:flex;align-items:center;justify-content:center;
}
.t-fire      .toast-ico{background:rgba(220,38,38,.15);color:var(--redfg)}
.t-smoke     .toast-ico{background:rgba(107,114,128,.15);color:var(--grayfg)}
.t-ppe       .toast-ico{background:rgba(217,119,6,.15);color:var(--amberfg)}
.t-fall      .toast-ico{background:rgba(124,58,237,.15);color:var(--purplefg)}
.t-intrusion .toast-ico{background:rgba(234,88,12,.15);color:var(--orangefg)}
.t-ok        .toast-ico{background:rgba(5,150,105,.15);color:var(--greenfg)}
.t-info      .toast-ico{background:rgba(37,99,235,.15);color:var(--bluefg)}
.toast-text strong{display:block;font-weight:600;color:var(--t1);margin-bottom:1px}
.toast-text span{color:var(--t2);font-size:.7rem}
@keyframes tin{from{opacity:0;transform:translateX(12px)}to{opacity:1;transform:none}}
@keyframes tout{to{opacity:0;transform:translateX(12px)}}

/* ─── MODAL ──────────────────────────────── */
.modal-overlay{
  display:none;position:fixed;inset:0;
  background:rgba(0,0,0,.6);backdrop-filter:blur(3px);
  z-index:100;align-items:center;justify-content:center;padding:16px;
}
.modal-overlay.active{display:flex}
.modal{
  background:var(--bg1);border:1px solid var(--b2);
  border-radius:8px;width:480px;max-width:100%;max-height:90vh;
  display:flex;flex-direction:column;overflow:hidden;
  box-shadow:0 16px 48px rgba(0,0,0,.6);
  animation:min .18s cubic-bezier(.4,0,.2,1);
}
@keyframes min{from{opacity:0;transform:scale(.98) translateY(6px)}to{opacity:1;transform:none}}
.modal-hdr{
  padding:16px 20px;border-bottom:1px solid var(--b);
  display:flex;align-items:center;justify-content:space-between;
}
.modal-hdr-left{display:flex;align-items:center;gap:10px}
.modal-hdr-ico{
  width:32px;height:32px;border-radius:5px;
  background:var(--bg3);border:1px solid var(--b2);
  display:flex;align-items:center;justify-content:center;flex-shrink:0;
}
.modal-hdr-text h2{font-size:.85rem;font-weight:700;color:var(--t1)}
.modal-hdr-text p{font-size:.7rem;color:var(--t3);margin-top:1px}
.modal-close{
  width:28px;height:28px;border-radius:4px;
  background:transparent;border:1px solid var(--b);
  color:var(--t3);cursor:pointer;font-size:.8rem;
  display:flex;align-items:center;justify-content:center;transition:all .15s;
}
.modal-close:hover{background:var(--bg2);color:var(--t1)}
.modal-body{overflow-y:auto;padding:16px 20px;display:flex;flex-direction:column;gap:16px}
.m-section{}
.m-sec-label{
  font-size:.62rem;font-weight:600;color:var(--t3);
  text-transform:uppercase;letter-spacing:.8px;
  margin-bottom:10px;padding-bottom:6px;border-bottom:1px solid var(--b);
}
.fg{margin-bottom:10px}
.fg:last-child{margin-bottom:0}
.fg label{display:block;font-size:.73rem;font-weight:500;color:var(--t2);margin-bottom:4px}
.fg input,.fg select{
  width:100%;padding:8px 11px;
  background:var(--bg2);border:1px solid var(--b2);
  border-radius:5px;color:var(--t1);font-size:.82rem;
  font-family:inherit;transition:border-color .15s;-webkit-appearance:none;
}
.fg input:focus,.fg select:focus{
  outline:none;border-color:var(--blue);
  box-shadow:0 0 0 2px rgba(37,99,235,.15);
}
.fg input::placeholder{color:var(--t4)}
.fg select option{background:var(--bg2)}
.frow{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.fhint{font-size:.68rem;color:var(--t3);margin-top:4px;line-height:1.5}
.fhint strong{color:var(--t2)}
/* ── Video upload area ── */
.video-upload-area{
  display:flex;flex-direction:column;align-items:center;justify-content:center;
  gap:6px;padding:20px;border:1.5px dashed var(--border);border-radius:8px;
  cursor:pointer;text-align:center;font-size:.75rem;color:var(--t3);
  transition:border-color .2s,background .2s;
}
.video-upload-area:hover{border-color:var(--accent);background:color-mix(in srgb,var(--accent) 5%,transparent);color:var(--t2)}
.trow{display:flex;align-items:center;gap:8px}
.trow label{font-size:.78rem;color:var(--t2);cursor:pointer;margin:0}
input[type=checkbox]{width:14px;height:14px;accent-color:var(--blue);cursor:pointer;flex-shrink:0}
input[type=time]{
  width:100%;padding:8px 11px;
  background:var(--bg2);border:1px solid var(--b2);
  border-radius:5px;color:var(--t1);font-size:.82rem;
  font-family:inherit;transition:border-color .15s;
  color-scheme:dark;
}
input[type=time]:focus{outline:none;border-color:var(--blue);box-shadow:0 0 0 2px rgba(37,99,235,.15)}
.modal-ftr{
  padding:12px 20px;border-top:1px solid var(--b);
  display:flex;gap:8px;justify-content:flex-end;
  background:var(--bg);flex-shrink:0;
}

/* ─── BUTTONS ────────────────────────────── */
.btn{
  display:inline-flex;align-items:center;gap:6px;
  padding:7px 16px;border-radius:5px;border:none;
  font-family:inherit;font-size:.78rem;font-weight:600;
  cursor:pointer;transition:all .15s;
}
.btn-primary{background:var(--blue);color:#fff}
.btn-primary:hover{background:var(--blue2)}
.btn-secondary{
  background:var(--bg3);color:var(--t2);
  border:1px solid var(--b2);
}
.btn-secondary:hover{background:var(--bg2) !important;color:var(--t1)}
.btn-ghost{
  background:transparent;color:var(--t2);
  border:1px solid var(--b2);
}
.btn-ghost:hover{background:var(--bg2);color:var(--t1)}
</style>
</head>
<body>

<!-- ─── TOP BAR ─── -->
<div class="topbar">
  <div class="tb-left">
    <div class="brand">
      <div class="brand-mark">
        <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
          <circle cx="8" cy="8" r="3" fill="white" opacity=".9"/>
          <circle cx="8" cy="8" r="6.5" stroke="white" stroke-width="1.2" opacity=".5"/>
          <circle cx="8" cy="8" r="4" stroke="white" stroke-width=".8" stroke-dasharray="2 2" opacity=".6"/>
        </svg>
      </div>
      <span class="brand-name">SecureVision</span>
    </div>
    <div class="brand-sep"></div>
    <span class="brand-module">Security Operations Center</span>
  </div>

  <div class="tb-center">
    <div class="ai-tag loading" id="fire-badge"><span class="dot"></span>🔥 Fuego</div>
    <div class="ai-tag loading" id="smoke-badge"><span class="dot"></span>💨 Humo</div>
    <div class="ai-tag loading" id="ppe-badge"><span class="dot"></span>🦺 EPP</div>
    <div class="ai-tag loading" id="fall-badge"><span class="dot"></span>🧍 Caídas</div>
    <div class="ai-tag loading" id="intrusion-badge"><span class="dot"></span>🚶 Intrusión</div>
  </div>

  <div class="tb-right">
    <button class="tbtn" id="smtp-btn" onclick="openSmtp()">
      <svg width="12" height="12" viewBox="0 0 12 12" fill="none">
        <rect x="1" y="2.5" width="10" height="7" rx="1" stroke="currentColor" stroke-width="1.1"/>
        <path d="M1 4l5 3 5-3" stroke="currentColor" stroke-width="1.1" stroke-linecap="round"/>
      </svg>
      <span class="sdot" id="smtp-dot"></span>
      Email
    </button>
    <button class="tbtn" id="fracttal-btn" onclick="openFracttal()" title="Integración Fracttal ONE IoT">
      <svg width="12" height="12" viewBox="0 0 12 12" fill="none">
        <rect x="1" y="3" width="10" height="7" rx="1" stroke="currentColor" stroke-width="1.1"/>
        <path d="M3.5 6.5h5M3.5 8h3" stroke="currentColor" stroke-width="1" stroke-linecap="round"/>
        <circle cx="10" cy="3" r="2" fill="var(--bg1)" stroke="currentColor" stroke-width="1"/>
        <path d="M10 2v1l.7.7" stroke="currentColor" stroke-width=".9" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
      <span class="sdot" id="fracttal-dot" style="background:var(--t4)"></span>
      IoT
    </button>
    <button class="icon-tbtn" onclick="openChangePassword()" title="Cambiar contraseña">
      <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
        <circle cx="7" cy="5.5" r="2.5" stroke="currentColor" stroke-width="1.1"/>
        <path d="M2 12.5c0-2.8 2.2-5 5-5s5 2.2 5 5" stroke="currentColor" stroke-width="1.1" stroke-linecap="round"/>
      </svg>
    </button>
    <a href="/logout" class="icon-tbtn" title="Cerrar sesión" style="text-decoration:none">
      <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
        <path d="M5 2H3a1 1 0 00-1 1v8a1 1 0 001 1h2" stroke="currentColor" stroke-width="1.1" stroke-linecap="round"/>
        <path d="M9.5 4.5L12 7l-2.5 2.5M12 7H5.5" stroke="currentColor" stroke-width="1.1" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
    </a>
    <button class="icon-tbtn" onclick="toggleAlerts()" title="Alertas">
      <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
        <path d="M7 1.5C5.07 1.5 3.5 3.07 3.5 5v2.5L2 9h10l-1.5-1.5V5C10.5 3.07 8.93 1.5 7 1.5z" stroke="currentColor" stroke-width="1.1" stroke-linejoin="round"/>
        <path d="M5.5 9v.5a1.5 1.5 0 003 0V9" stroke="currentColor" stroke-width="1.1"/>
      </svg>
      <span class="notif-pip" id="notif-dot"></span>
    </button>
  </div>
</div>

<!-- ─── LAYOUT ─── -->
<div class="layout">

  <!-- SIDEBAR -->
  <nav class="sidebar">
    <div class="sb-section">
      <div class="sb-label">Monitor</div>
      <div class="sb-item active">
        <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
          <rect x="1" y="1" width="5.5" height="5.5" rx="1" stroke="currentColor" stroke-width="1.1"/>
          <rect x="7.5" y="1" width="5.5" height="5.5" rx="1" stroke="currentColor" stroke-width="1.1"/>
          <rect x="1" y="7.5" width="5.5" height="5.5" rx="1" stroke="currentColor" stroke-width="1.1"/>
          <rect x="7.5" y="7.5" width="5.5" height="5.5" rx="1" stroke="currentColor" stroke-width="1.1"/>
        </svg>
        Vista en vivo
        <span class="sb-badge" id="sb-cam-count">0</span>
      </div>
      <div class="sb-item" onclick="toggleAlerts()">
        <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
          <path d="M7 1.5C5.07 1.5 3.5 3.07 3.5 5v2.5L2 9h10l-1.5-1.5V5C10.5 3.07 8.93 1.5 7 1.5z" stroke="currentColor" stroke-width="1.1" stroke-linejoin="round"/>
          <path d="M5.5 9v.5a1.5 1.5 0 003 0V9" stroke="currentColor" stroke-width="1.1"/>
        </svg>
        Historial alertas
        <span class="sb-badge" id="sb-alert-count">0</span>
      </div>
    </div>

    <div class="sb-divider"></div>

    <div class="sb-section">
      <div class="sb-label">Cámaras</div>
      <div class="sb-item" onclick="openModal()">
        <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
          <circle cx="7" cy="7" r="5.5" stroke="currentColor" stroke-width="1.1"/>
          <path d="M7 4.5v5M4.5 7h5" stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/>
        </svg>
        Agregar cámara
      </div>
      <div class="sb-item" onclick="loadCameras()">
        <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
          <path d="M12 7A5 5 0 112.5 4" stroke="currentColor" stroke-width="1.1" stroke-linecap="round"/>
          <path d="M2.5 1.5V4H5" stroke="currentColor" stroke-width="1.1" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
        Actualizar
      </div>
    </div>

    <div class="sb-divider"></div>

    <div class="sb-section">
      <div class="sb-label">Configuración</div>
      <div class="sb-item" onclick="openSmtp()">
        <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
          <rect x="1.5" y="3" width="11" height="8" rx="1" stroke="currentColor" stroke-width="1.1"/>
          <path d="M1.5 5l5.5 3.5L12.5 5" stroke="currentColor" stroke-width="1.1" stroke-linecap="round"/>
        </svg>
        Email / SMTP
      </div>
      <div class="sb-item" onclick="openWhatsapp()">
        <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
          <circle cx="7" cy="7" r="5.5" stroke="currentColor" stroke-width="1.1"/>
          <path d="M4.5 5.5C4.5 5.5 5 4 7 4c1.5 0 2.5 1 2.5 2s-1 1.5-1.5 2v.5M7 10v.5" stroke="currentColor" stroke-width="1.1" stroke-linecap="round"/>
        </svg>
        WhatsApp
        <span class="sb-badge" id="wa-sb-dot" style="display:none;background:rgba(5,150,105,.15);color:var(--greenfg)">ON</span>
      </div>
      <div class="sb-item" onclick="openFracttal()">
        <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
          <rect x="1" y="3" width="12" height="8" rx="1.5" stroke="currentColor" stroke-width="1.1"/>
          <path d="M4 6.5h6M4 8.5h4" stroke="currentColor" stroke-width="1.1" stroke-linecap="round"/>
          <circle cx="11" cy="3" r="2.5" fill="var(--bg1)" stroke="currentColor" stroke-width="1.1"/>
          <path d="M11 1.8v1.2l.8.8" stroke="currentColor" stroke-width="1" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
        Integraciones IoT
        <span class="sb-badge" id="fracttal-sb-dot" style="display:none;background:rgba(5,150,105,.15);color:var(--greenfg)">ON</span>
      </div>
      <div class="sb-item" onclick="openModelParams()">
        <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
          <circle cx="7" cy="7" r="5.5" stroke="currentColor" stroke-width="1.1"/>
          <path d="M4.5 7h5M7 4.5v5" stroke="currentColor" stroke-width="1" stroke-linecap="round" opacity=".4"/>
          <circle cx="7" cy="7" r="1.8" fill="currentColor" opacity=".7"/>
          <path d="M7 1.5V3M7 11v1.5M1.5 7H3M11 7h1.5" stroke="currentColor" stroke-width="1.1" stroke-linecap="round"/>
        </svg>
        Parámetros IA
      </div>
    </div>

    <div class="sb-bottom">
      <div class="sb-stat">
        <span class="sb-stat-label">En línea</span>
        <span class="sb-stat-val" id="stat-online">0 / 0</span>
      </div>
      <div class="sb-stat">
        <span class="sb-stat-label">Alertas activas</span>
        <span class="sb-stat-val" id="stat-active-alerts">0</span>
      </div>
    </div>
  </nav>

  <!-- MAIN -->
  <div class="main">

    <!-- PAGE HEADER -->
    <div class="page-hdr">
      <div>
        <div class="page-title">Vista en vivo</div>
        <div class="page-sub" id="page-sub">Cargando cámaras...</div>
      </div>
      <div class="page-actions">
        <button class="btn btn-ghost" onclick="loadCameras()">
          <svg width="12" height="12" viewBox="0 0 12 12" fill="none">
            <path d="M11 6A5 5 0 112 3.5" stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/>
            <path d="M2 1.5V3.5H4" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round"/>
          </svg>
          Actualizar
        </button>
        <button class="btn btn-primary" onclick="openModal()">
          <svg width="12" height="12" viewBox="0 0 12 12" fill="none">
            <path d="M6 1.5v9M1.5 6h9" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>
          </svg>
          Nueva cámara
        </button>
      </div>
    </div>

    <!-- STAT STRIP -->
    <div class="stat-strip">
      <div class="stat-cell">
        <div class="sc-val" id="stat-total">0</div>
        <div class="sc-label">Total cámaras</div>
      </div>
      <div class="stat-cell">
        <div class="sc-val" id="stat-online-main">0</div>
        <div class="sc-label">En línea</div>
        <div class="sc-indicator"><span class="sc-dot g"></span>Activas</div>
      </div>
    </div>

    <!-- GRID -->
    <div class="content">
      <div class="grid" id="camera-grid">
        <div class="empty-wrap">
          <div class="empty-icon">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
              <path d="M15 10l4.553-2.276A1 1 0 0121 8.723v6.554a1 1 0 01-1.447.894L15 14M5 8h10a2 2 0 012 2v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4a2 2 0 012-2z" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" opacity=".5"/>
            </svg>
          </div>
          <div class="empty-title">Sin cámaras configuradas</div>
          <div class="empty-sub">Agrega una cámara IP, EZVIZ, Hikvision, Dahua o webcam para comenzar el monitoreo</div>
          <button class="btn btn-primary" onclick="openModal()" style="margin-top:4px;font-size:.78rem">
            <svg width="12" height="12" viewBox="0 0 12 12" fill="none">
              <path d="M6 1.5v9M1.5 6h9" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>
            </svg>Nueva cámara
          </button>
        </div>
      </div>
    </div>

  </div><!-- /main -->
</div><!-- /layout -->

<!-- ─── TOASTS ─── -->
<div id="toast-wrap"></div>

<!-- ─── ALERTS PANEL ─── -->
<div class="alerts-panel" id="alerts-panel">
  <div class="ap-hdr">
    <div class="ap-hdr-left">
      <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
        <path d="M7 1.5C5.07 1.5 3.5 3.07 3.5 5v2.5L2 9h10l-1.5-1.5V5C10.5 3.07 8.93 1.5 7 1.5z" stroke="currentColor" stroke-width="1.1" stroke-linejoin="round" opacity=".6"/>
        <path d="M5.5 9v.5a1.5 1.5 0 003 0V9" stroke="currentColor" stroke-width="1.1" opacity=".6"/>
      </svg>
      <span class="ap-title">Historial de alertas</span>
      <span class="ap-cnt" id="ap-count">0</span>
    </div>
    <button class="ap-close" onclick="toggleAlerts()">
      <svg width="10" height="10" viewBox="0 0 10 10" fill="none">
        <path d="M1 1l8 8M9 1L1 9" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/>
      </svg>
    </button>
  </div>
  <div class="ap-list" id="alerts-list">
    <div class="ap-empty">
      <div class="ap-empty-icon">
        <svg width="20" height="20" viewBox="0 0 20 20" fill="none">
          <path d="M10 2C7.24 2 5 4.24 5 7v4L3 13h14l-2-2V7c0-2.76-2.24-5-5-5z" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round" opacity=".4"/>
        </svg>
      </div>
      <div class="ap-empty-text">Sin alertas registradas</div>
    </div>
  </div>
</div>

<!-- ─── MODAL CÁMARA ─── -->
<div class="modal-overlay" id="modal">
  <div class="modal">
    <div class="modal-hdr">
      <div class="modal-hdr-left">
        <div class="modal-hdr-ico">
          <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
            <path d="M10 6.5l3.3-1.65A.75.75 0 0114.5 5.5v5a.75.75 0 01-1.2.6L10 9.5M3 5h7a1.5 1.5 0 011.5 1.5v3A1.5 1.5 0 0110 11H3a1.5 1.5 0 01-1.5-1.5v-3A1.5 1.5 0 013 5z" stroke="currentColor" stroke-width="1.1" stroke-linecap="round" stroke-linejoin="round" opacity=".7"/>
          </svg>
        </div>
        <div class="modal-hdr-text">
          <h2 id="modal-title">Nueva cámara</h2>
          <p>Configura la conexión y detección</p>
        </div>
      </div>
      <button class="modal-close" onclick="closeModal()">
        <svg width="10" height="10" viewBox="0 0 10 10" fill="none">
          <path d="M1 1l8 8M9 1L1 9" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/>
        </svg>
      </button>
    </div>
    <input type="hidden" id="edit-id">
    <div class="modal-body">

      <div class="m-section">
        <div class="m-sec-label">Identificación</div>
        <div class="fg">
          <label>Nombre</label>
          <input type="text" id="f-name" placeholder="Ej: Entrada principal, Almacén Norte">
        </div>
        <div class="fg">
          <label>Tipo de dispositivo</label>
          <select id="f-type" onchange="onTypeChange()">
            <option value="webcam">Webcam — PC local</option>
            <option value="ezviz">EZVIZ</option>
            <option value="hikvision">Hikvision</option>
            <option value="dahua">Dahua</option>
            <option value="custom">URL RTSP personalizada</option>
            <option value="video">📹 Video de prueba (archivo)</option>
          </select>
        </div>
      </div>

      <div class="m-section" id="fields-webcam">
        <div class="m-sec-label">Dispositivo local</div>
        <div class="fg">
          <label>Seleccionar cámara</label>
          <select id="f-device-index"><option value="0">Cámara 0 (principal)</option></select>
        </div>
        <button type="button" class="btn btn-ghost" style="width:100%;justify-content:center;font-size:.75rem" onclick="detectWebcams()">
          <svg width="12" height="12" viewBox="0 0 12 12" fill="none">
            <circle cx="5" cy="5" r="3.5" stroke="currentColor" stroke-width="1.2"/>
            <path d="M8.5 8.5L11 11" stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/>
          </svg>
          Detectar cámaras disponibles
        </button>
      </div>

      <div class="m-section" id="fields-standard" style="display:none">
        <div class="m-sec-label">Conexión de red</div>
        <div class="frow">
          <div class="fg"><label>Dirección IP</label><input type="text" id="f-ip" placeholder="192.168.1.100"></div>
          <div class="fg"><label>Puerto RTSP</label><input type="number" id="f-port" value="554"></div>
        </div>
        <div class="frow">
          <div class="fg"><label>Usuario</label><input type="text" id="f-user" value="admin"></div>
          <div class="fg"><label>Contraseña</label><input type="password" id="f-password" placeholder="••••••••"></div>
        </div>
      </div>

      <div class="m-section" id="fields-custom" style="display:none">
        <div class="m-sec-label">URL personalizada</div>
        <div class="fg">
          <label>URL RTSP</label>
          <input type="text" id="f-custom-url" placeholder="rtsp://usuario:clave@ip:554/ruta">
        </div>
      </div>

      <div class="m-section" id="fields-video" style="display:none">
        <div class="m-sec-label">Archivo de video</div>
        <input type="hidden" id="f-video-path" value="">
        <div class="fg">
          <label>Seleccionar video</label>
          <label class="video-upload-area" id="video-upload-label" for="f-video-file">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none" style="opacity:.5">
              <rect x="2" y="5" width="20" height="14" rx="2" stroke="currentColor" stroke-width="1.4"/>
              <path d="M15 12l-5 3V9l5 3z" fill="currentColor" opacity=".7"/>
            </svg>
            <span id="video-file-label">Haz clic para seleccionar video</span>
            <span style="font-size:.7rem;opacity:.5">MP4 · AVI · MOV · MKV · WEBM</span>
          </label>
          <input type="file" id="f-video-file" accept=".mp4,.avi,.mov,.mkv,.webm,.m4v,.flv,.ts"
                 style="display:none" onchange="onVideoFileChange(this)">
        </div>
        <div id="video-upload-progress" style="display:none">
          <div class="fhint" id="video-upload-status">Subiendo…</div>
          <div style="height:4px;background:var(--border);border-radius:2px;margin-top:6px;overflow:hidden">
            <div id="video-progress-bar" style="height:100%;background:var(--accent);width:0%;transition:width .3s"></div>
          </div>
        </div>
        <div class="fhint">El video se reproducirá en loop. Ideal para probar la detección sin cámara real.</div>
      </div>

      <div class="m-section">
        <div class="m-sec-label">Detección IA</div>
        <div class="fg">
          <label>Modo de análisis</label>
          <select id="f-detection-mode" onchange="onDetectionModeChange()">
            <option value="none">Sin detección IA</option>
            <optgroup label="── Individuales ──────────────">
            <option value="fire">Incendio (fuego)</option>
            <option value="smoke">Humo</option>
            <option value="ppe">EPP — casco y chaleco</option>
            <option value="fall">Caída de personas</option>
            <option value="intrusion">Intrusión / zona restringida</option>
            </optgroup>
            <optgroup label="── Combinados ────────────────">
            <option value="fire_smoke">Incendio + Humo</option>
            <option value="both">Incendio + EPP</option>
            <option value="safety">EPP + Caídas + Intrusión</option>
            <option value="full">Monitoreo completo (todos)</option>
            </optgroup>
          </select>
        </div>
        <div class="fg">
          <label>Correo de notificación</label>
          <input type="email" id="f-alert-email" placeholder="seguridad@empresa.com">
          <div class="fhint">Se enviará un correo con foto de evidencia al activarse una alerta. Requiere SMTP configurado.</div>
        </div>
        <div class="fg">
          <label>Intervalo entre correos de alerta</label>
          <select id="f-alert-interval">
            <option value="5">Cada 5 minutos</option>
            <option value="10">Cada 10 minutos</option>
            <option value="15" selected>Cada 15 minutos (recomendado)</option>
            <option value="30">Cada 30 minutos</option>
            <option value="45">Cada 45 minutos</option>
            <option value="60">Cada 1 hora</option>
          </select>
          <div class="fhint">Tiempo mínimo entre correos del mismo tipo de alerta por esta cámara.</div>
        </div>
      </div>

      <!-- ── Horario de detección (solo intrusión) ── -->
      <div class="m-section" id="fields-schedule" style="display:none">
        <div class="m-sec-label">
          🕐 Horario de detección de personas
        </div>
        <div class="trow fg">
          <input type="checkbox" id="f-schedule-enabled" onchange="onScheduleToggle()">
          <label for="f-schedule-enabled">Activar horario — solo alertar en el rango configurado</label>
        </div>
        <div id="schedule-time-fields" style="display:none">
          <div class="frow" style="margin-top:10px">
            <div class="fg">
              <label>Hora de inicio</label>
              <input type="time" id="f-schedule-start" value="22:00">
              <div class="fhint">Ejemplo: <strong>22:00</strong> (10 pm)</div>
            </div>
            <div class="fg">
              <label>Hora de fin</label>
              <input type="time" id="f-schedule-end" value="06:00">
              <div class="fhint">Puede cruzar medianoche. Ejemplo: <strong>06:00</strong></div>
            </div>
          </div>
          <div class="fhint" id="schedule-preview" style="margin-top:6px;color:var(--bluefg)"></div>
        </div>
      </div>

    </div>
    <div class="modal-ftr">
      <button class="btn btn-ghost" onclick="closeModal()">Cancelar</button>
      <button class="btn btn-primary" onclick="saveCamera()">Guardar cámara</button>
    </div>
  </div>
</div>

<!-- ─── MODAL SMTP ─── -->
<div class="modal-overlay" id="smtp-modal">
  <div class="modal">
    <div class="modal-hdr">
      <div class="modal-hdr-left">
        <div class="modal-hdr-ico">
          <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
            <rect x="1.5" y="3.5" width="13" height="9" rx="1.5" stroke="currentColor" stroke-width="1.1" opacity=".7"/>
            <path d="M1.5 5.5l6.5 4 6.5-4" stroke="currentColor" stroke-width="1.1" stroke-linecap="round" opacity=".7"/>
          </svg>
        </div>
        <div class="modal-hdr-text">
          <h2>Notificaciones por correo</h2>
          <p>Configuración SMTP para alertas automáticas</p>
        </div>
      </div>
      <button class="modal-close" onclick="closeSmtp()">
        <svg width="10" height="10" viewBox="0 0 10 10" fill="none">
          <path d="M1 1l8 8M9 1L1 9" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/>
        </svg>
      </button>
    </div>
    <div class="modal-body">

      <div class="m-section">
        <div class="m-sec-label">Estado</div>
        <div class="trow">
          <input type="checkbox" id="s-enabled">
          <label for="s-enabled">Habilitar envío automático de alertas por correo</label>
        </div>
      </div>

      <div class="m-section">
        <div class="m-sec-label">Servidor de salida</div>
        <div class="frow">
          <div class="fg"><label>Host SMTP</label><input type="text" id="s-host" placeholder="smtp.gmail.com"></div>
          <div class="fg"><label>Puerto</label><input type="number" id="s-port" value="587"></div>
        </div>
        <div class="fg">
          <label>Correo remitente</label>
          <input type="email" id="s-user" placeholder="correo@gmail.com">
        </div>
        <div class="fg">
          <label>Contraseña / App Password</label>
          <input type="password" id="s-password" placeholder="••••••••••••••••">
          <div class="fhint">Gmail requiere una <strong>App Password</strong> — Cuenta Google › Seguridad › Contraseñas de aplicaciones.</div>
        </div>
        <div class="trow" style="margin-top:8px">
          <input type="checkbox" id="s-tls" checked>
          <label for="s-tls">Usar STARTTLS (recomendado para puerto 587)</label>
        </div>
      </div>

      <div class="m-section">
        <div class="m-sec-label">Prueba de conexión</div>
        <div class="fg">
          <label>Destinatario de prueba</label>
          <div style="display:flex;gap:8px">
            <input type="email" id="s-test-email" placeholder="destinatario@empresa.com" style="flex:1">
            <button class="btn btn-secondary" style="flex-shrink:0;white-space:nowrap" onclick="sendTestEmail()">Enviar prueba</button>
          </div>
          <div id="s-test-result" class="fhint" style="margin-top:6px;min-height:14px"></div>
        </div>
      </div>

    </div>
    <div class="modal-ftr">
      <button class="btn btn-ghost" onclick="closeSmtp()">Cancelar</button>
      <button class="btn btn-primary" onclick="saveSmtp()">Guardar configuración</button>
    </div>
  </div>
</div>

<!-- ─── MODAL CAMBIAR CONTRASEÑA ─── -->
<div class="modal-overlay" id="pwd-modal">
  <div class="modal" style="width:400px">
    <div class="modal-hdr">
      <div class="modal-hdr-left">
        <div class="modal-hdr-ico">
          <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
            <circle cx="8" cy="6" r="3" stroke="currentColor" stroke-width="1.1" opacity=".7"/>
            <path d="M2 14c0-3.3 2.7-6 6-6s6 2.7 6 6" stroke="currentColor" stroke-width="1.1" stroke-linecap="round" opacity=".7"/>
          </svg>
        </div>
        <div class="modal-hdr-text">
          <h2>Cambiar contraseña</h2>
          <p>Actualiza tus credenciales de acceso</p>
        </div>
      </div>
      <button class="modal-close" onclick="closeChangePassword()">
        <svg width="10" height="10" viewBox="0 0 10 10" fill="none">
          <path d="M1 1l8 8M9 1L1 9" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/>
        </svg>
      </button>
    </div>
    <div class="modal-body">
      <div class="fg">
        <label>Contraseña actual</label>
        <input type="password" id="pwd-current" placeholder="••••••••">
      </div>
      <div class="fg">
        <label>Nueva contraseña</label>
        <input type="password" id="pwd-new" placeholder="Mínimo 6 caracteres">
      </div>
      <div class="fg">
        <label>Confirmar nueva contraseña</label>
        <input type="password" id="pwd-confirm" placeholder="Repite la nueva contraseña">
      </div>
      <div id="pwd-result" class="fhint" style="min-height:14px"></div>
    </div>
    <div class="modal-ftr">
      <button class="btn btn-ghost" onclick="closeChangePassword()">Cancelar</button>
      <button class="btn btn-primary" onclick="saveChangePassword()">Guardar contraseña</button>
    </div>
  </div>
</div>

<!-- ─── MODAL WHATSAPP ─── -->
<div class="modal-overlay" id="whatsapp-modal">
  <div class="modal" style="width:500px">
    <div class="modal-hdr">
      <div class="modal-hdr-left">
        <div class="modal-hdr-ico" style="background:rgba(37,211,102,.1);border-color:rgba(37,211,102,.25)">
          <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
            <circle cx="8" cy="8" r="6.5" stroke="#25d366" stroke-width="1.2"/>
            <path d="M5 8.5c.5 1 1.5 2 3 2.5l1-.5c.3-.1.6 0 .7.3l.5 1c.1.3 0 .6-.3.7C7.5 13 4 11 3.5 8c-.1-.3.1-.6.4-.7l1-.3c.3-.1.6.1.7.4l.4 1.1z" fill="#25d366" opacity=".9"/>
          </svg>
        </div>
        <div class="modal-hdr-text">
          <h2>Notificaciones por WhatsApp</h2>
          <p>Envía alertas a tu WhatsApp vía Callmebot (gratuito)</p>
        </div>
      </div>
      <button class="modal-close" onclick="closeWhatsapp()">
        <svg width="10" height="10" viewBox="0 0 10 10" fill="none">
          <path d="M1 1l8 8M9 1L1 9" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/>
        </svg>
      </button>
    </div>
    <div class="modal-body">

      <div class="m-section">
        <div class="m-sec-label">Estado</div>
        <div class="trow">
          <input type="checkbox" id="wa-enabled">
          <label for="wa-enabled">Habilitar notificaciones por WhatsApp</label>
        </div>
      </div>

      <div class="m-section">
        <div class="m-sec-label">Configuración Callmebot</div>
        <div class="fg">
          <label>Número de WhatsApp (con código de país)</label>
          <input type="text" id="wa-phone" placeholder="+573001234567">
          <div class="fhint">Incluye el código de país. Ej: <strong>+57</strong> para Colombia.</div>
        </div>
        <div class="fg">
          <label>API Key de Callmebot</label>
          <input type="text" id="wa-apikey" placeholder="123456">
        </div>
        <div class="fg">
          <label>Cooldown entre mensajes (minutos)</label>
          <select id="wa-cooldown">
            <option value="5">Cada 5 minutos</option>
            <option value="10">Cada 10 minutos</option>
            <option value="15" selected>Cada 15 minutos (recomendado)</option>
            <option value="30">Cada 30 minutos</option>
            <option value="60">Cada 1 hora</option>
          </select>
        </div>
      </div>

      <div class="m-section" style="background:rgba(37,211,102,.05);border:1px solid rgba(37,211,102,.15);border-radius:6px;padding:12px 14px">
        <div class="m-sec-label" style="color:rgba(37,211,102,.8)">Cómo activar Callmebot (gratis)</div>
        <div class="fhint" style="line-height:1.8">
          1. Agrega <strong>+34 644 60 27 17</strong> a tus contactos de WhatsApp.<br>
          2. Envíale el mensaje: <strong>I allow callmebot to send me messages</strong><br>
          3. Recibirás tu <strong>API Key</strong> en segundos.<br>
          4. Ingresa tu número y esa API Key aquí.
        </div>
      </div>

      <div class="m-section">
        <div class="m-sec-label">Prueba de conexión</div>
        <div style="display:flex;gap:8px;align-items:flex-start">
          <button class="btn btn-secondary" style="flex-shrink:0;white-space:nowrap;border-color:rgba(37,211,102,.3);color:#25d366" onclick="testWhatsapp()">
            Enviar mensaje de prueba
          </button>
          <div id="wa-test-result" class="fhint" style="flex:1;padding-top:8px;min-height:14px"></div>
        </div>
      </div>

    </div>
    <div class="modal-ftr">
      <button class="btn btn-ghost" onclick="closeWhatsapp()">Cancelar</button>
      <button class="btn btn-primary" style="background:#25d366;border-color:#25d366" onclick="saveWhatsapp()">Guardar</button>
    </div>
  </div>
</div>

<!-- ─── MODAL FRACTTAL IoT ─── -->
<div class="modal-overlay" id="fracttal-modal">
  <div class="modal" style="width:520px">
    <div class="modal-hdr">
      <div class="modal-hdr-left">
        <div class="modal-hdr-ico" style="background:rgba(5,150,105,.12);border-color:rgba(5,150,105,.2)">
          <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
            <rect x="1" y="4" width="14" height="9" rx="1.5" stroke="var(--greenfg)" stroke-width="1.1"/>
            <path d="M4.5 8h7M4.5 10h5" stroke="var(--greenfg)" stroke-width="1.1" stroke-linecap="round"/>
            <circle cx="13" cy="4" r="3" fill="var(--bg1)" stroke="var(--greenfg)" stroke-width="1.1"/>
            <path d="M13 2.5v1.5l1 1" stroke="var(--greenfg)" stroke-width="1" stroke-linecap="round" stroke-linejoin="round"/>
          </svg>
        </div>
        <div class="modal-hdr-text">
          <h2>Integraciones IoT — Fracttal ONE</h2>
          <p>Envía señales de alarma (PE=1) y estado normal (PE=0) a la API IoT</p>
        </div>
      </div>
      <button class="modal-close" onclick="closeFracttal()">
        <svg width="10" height="10" viewBox="0 0 10 10" fill="none">
          <path d="M1 1l8 8M9 1L1 9" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/>
        </svg>
      </button>
    </div>
    <div class="modal-body">

      <div class="m-section">
        <div class="m-sec-label">Estado</div>
        <div class="trow">
          <input type="checkbox" id="fr-enabled">
          <label for="fr-enabled">Habilitar integración con Fracttal ONE IoT</label>
        </div>
        <div class="fhint" style="margin-top:8px">
          Cuando hay una alarma se envía <strong>PE=1</strong>. Cada cierto tiempo en estado normal se envía <strong>PE=0</strong>.
        </div>
      </div>

      <div class="m-section">
        <div class="m-sec-label">Credenciales API</div>
        <div class="fg">
          <label>URL del endpoint IoT</label>
          <input type="text" id="fr-api-url" placeholder="https://box.fracttal.com/iot/advantech/io_log">
        </div>
        <div class="frow">
          <div class="fg"><label>Usuario</label><input type="text" id="fr-user" placeholder="usuario@fracttal.com"></div>
          <div class="fg"><label>Contraseña</label><input type="password" id="fr-password" placeholder="••••••••"></div>
        </div>
      </div>

      <div class="m-section">
        <div class="m-sec-label">Identificación del dispositivo</div>
        <div class="frow">
          <div class="fg">
            <label>MAC Address</label>
            <input type="text" id="fr-mac" placeholder="00:00:00:00:00:01">
          </div>
          <div class="fg">
            <label>UID</label>
            <input type="text" id="fr-uid" placeholder="FRACTTAL_X/00:00:00:00:00:01">
          </div>
        </div>
        <div class="fhint">El UID generalmente tiene el formato <strong>FRACTTAL_X/&lt;MAC&gt;</strong></div>
      </div>

      <div class="m-section">
        <div class="m-sec-label">Intervalos de envío</div>
        <div class="frow">
          <div class="fg">
            <label>Cooldown en alarma (segundos)</label>
            <input type="number" id="fr-alarm-cooldown" value="30" min="5" max="3600">
            <div class="fhint">Mínimo entre envíos PE=1 cuando hay alertas activas.</div>
          </div>
          <div class="fg">
            <label>Intervalo en estado normal (minutos)</label>
            <input type="number" id="fr-normal-interval" value="15" min="1" max="1440">
            <div class="fhint">Frecuencia de envío PE=0 cuando todo está en calma.</div>
          </div>
        </div>
      </div>

      <div class="m-section">
        <div class="m-sec-label">Prueba de conexión</div>
        <div style="display:flex;gap:8px;align-items:flex-start">
          <button class="btn btn-secondary" style="flex-shrink:0;white-space:nowrap" onclick="testFracttal()">Enviar PE=0 de prueba</button>
          <div id="fr-test-result" class="fhint" style="flex:1;padding-top:8px;min-height:14px"></div>
        </div>
        <div class="fhint" id="fr-last-status" style="margin-top:6px;opacity:.6">Último envío: —</div>
      </div>

    </div>
    <div class="modal-ftr">
      <button class="btn btn-ghost" onclick="closeFracttal()">Cancelar</button>
      <button class="btn btn-primary" style="background:var(--green)" onclick="saveFracttal()">Guardar integración</button>
    </div>
  </div>
</div>

<!-- ─── MODAL PARÁMETROS IA ─── -->
<div class="modal-overlay" id="ai-params-modal">
  <div class="modal" style="width:560px">
    <div class="modal-hdr">
      <div class="modal-hdr-left">
        <div class="modal-hdr-ico" style="background:rgba(124,58,237,.12);border-color:rgba(124,58,237,.25)">
          <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
            <circle cx="8" cy="8" r="6" stroke="#a78bfa" stroke-width="1.1"/>
            <circle cx="8" cy="8" r="2" fill="#a78bfa" opacity=".8"/>
            <path d="M8 2v2M8 12v2M2 8h2M12 8h2" stroke="#a78bfa" stroke-width="1.2" stroke-linecap="round"/>
          </svg>
        </div>
        <div class="modal-hdr-text">
          <h2>Parámetros de modelos IA</h2>
          <p>Ajusta confianza e imagen por detector para mejorar la calidad de detección</p>
        </div>
      </div>
      <button class="modal-close" onclick="closeModelParams()">
        <svg width="10" height="10" viewBox="0 0 10 10" fill="none">
          <path d="M1 1l8 8M9 1L1 9" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/>
        </svg>
      </button>
    </div>
    <div class="modal-body">

      <div class="m-section">
        <div class="m-sec-label">Parámetros generales</div>
        <div class="fhint" style="margin-bottom:10px">Controlan la frecuencia de análisis y el número de frames consecutivos necesarios para confirmar una alerta.</div>
        <div class="frow">
          <div class="fg">
            <label>Analizar 1 de cada N frames</label>
            <input type="number" id="ai-detect-every" value="3" min="1" max="30">
            <div class="fhint">Menor = más análisis = mayor carga de CPU. Recomendado: 3–5.</div>
          </div>
          <div class="fg">
            <label>Frames consecutivos para confirmar</label>
            <input type="number" id="ai-consec-needed" value="3" min="1" max="30">
            <div class="fhint">Mayor = menos falsos positivos pero detección más lenta. Recomendado: 2–5.</div>
          </div>
        </div>
      </div>

      <div class="m-section">
        <div class="m-sec-label">Detector de Fuego</div>
        <div class="frow">
          <div class="fg">
            <label>Confianza mínima (<span id="fire-conf-val">35</span>%)</label>
            <input type="range" id="ai-fire-conf" min="5" max="95" step="5" value="35"
              oninput="document.getElementById('fire-conf-val').textContent=this.value">
            <div class="fhint">Bajo = detecta más pero con más falsos positivos. Alto = solo detecta con mucha certeza.</div>
          </div>
          <div class="fg">
            <label>Tamaño de imagen (imgsz)</label>
            <select id="ai-fire-imgsz">
              <option value="320">320 — más rápido</option>
              <option value="416">416</option>
              <option value="640" selected>640 — más preciso</option>
              <option value="1280">1280 — máxima precisión</option>
            </select>
            <div class="fhint">Mayor resolución = mejor calidad pero más lento.</div>
          </div>
        </div>
      </div>

      <div class="m-section">
        <div class="m-sec-label">Detector de Humo</div>
        <div class="frow">
          <div class="fg">
            <label>Confianza mínima (<span id="smoke-conf-val">45</span>%)</label>
            <input type="range" id="ai-smoke-conf" min="5" max="95" step="5" value="45"
              oninput="document.getElementById('smoke-conf-val').textContent=this.value">
          </div>
          <div class="fg">
            <label>Tamaño de imagen (imgsz)</label>
            <select id="ai-smoke-imgsz">
              <option value="320">320 — más rápido</option>
              <option value="416" selected>416</option>
              <option value="640">640 — más preciso</option>
              <option value="1280">1280 — máxima precisión</option>
            </select>
          </div>
        </div>
      </div>

      <div class="m-section">
        <div class="m-sec-label">Detector de EPP (casco / chaleco)</div>
        <div class="frow">
          <div class="fg">
            <label>Confianza mínima (<span id="ppe-conf-val">55</span>%)</label>
            <input type="range" id="ai-ppe-conf" min="5" max="95" step="5" value="55"
              oninput="document.getElementById('ppe-conf-val').textContent=this.value">
          </div>
          <div class="fg">
            <label>Tamaño de imagen (imgsz)</label>
            <select id="ai-ppe-imgsz">
              <option value="320">320 — más rápido</option>
              <option value="416" selected>416</option>
              <option value="640">640 — más preciso</option>
              <option value="1280">1280 — máxima precisión</option>
            </select>
          </div>
        </div>
      </div>

      <div class="m-section">
        <div class="m-sec-label">Detector de Caídas</div>
        <div class="frow">
          <div class="fg">
            <label>Confianza mínima (<span id="fall-conf-val">55</span>%)</label>
            <input type="range" id="ai-fall-conf" min="5" max="95" step="5" value="55"
              oninput="document.getElementById('fall-conf-val').textContent=this.value">
          </div>
          <div class="fg">
            <label>Tamaño de imagen (imgsz)</label>
            <select id="ai-fall-imgsz">
              <option value="320">320 — más rápido</option>
              <option value="416" selected>416</option>
              <option value="640">640 — más preciso</option>
              <option value="1280">1280 — máxima precisión</option>
            </select>
          </div>
        </div>
      </div>

      <div class="m-section">
        <div class="m-sec-label">Detector de Intrusión</div>
        <div class="frow">
          <div class="fg">
            <label>Confianza mínima (<span id="intr-conf-val">45</span>%)</label>
            <input type="range" id="ai-intr-conf" min="5" max="95" step="5" value="45"
              oninput="document.getElementById('intr-conf-val').textContent=this.value">
          </div>
          <div class="fg">
            <label>Tamaño de imagen (imgsz)</label>
            <select id="ai-intr-imgsz">
              <option value="320">320 — más rápido</option>
              <option value="416" selected>416</option>
              <option value="640">640 — más preciso</option>
              <option value="1280">1280 — máxima precisión</option>
            </select>
          </div>
        </div>
      </div>

    </div>
    <div class="modal-ftr">
      <button class="btn btn-ghost" onclick="closeModelParams()">Cancelar</button>
      <button class="btn btn-primary" style="background:#7c3aed;border-color:#7c3aed" onclick="saveModelParams()">Guardar parámetros</button>
    </div>
  </div>
</div>

<script>
// ── State ──────────────────────────────────────────
let cameraData   = {};
let alertsOpen   = false;
let alertsCount  = 0;
let notifGranted = false;

if ('Notification' in window)
  Notification.requestPermission().then(p => notifGranted = p==='granted');

// ── Toast system ───────────────────────────────────
function toast(ico, title, sub='', type='info', dur=4000) {
  const tc  = document.getElementById('toast-wrap');
  const el  = document.createElement('div');
  el.className = `toast t-${type}`;
  el.innerHTML = `<div class="toast-ico">${ico}</div>
    <div class="toast-text"><strong>${title}</strong>${sub?`<span>${sub}</span>`:''}</div>`;
  tc.appendChild(el);
  setTimeout(()=>{ el.classList.add('out'); setTimeout(()=>el.remove(), 250); }, dur);
}

// ── Toast SVG icons ────────────────────────────────
const ICO = {
  ok:        `<svg width="12" height="12" viewBox="0 0 12 12" fill="none"><path d="M2 6l3 3 5-5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
  warn:      `<svg width="12" height="12" viewBox="0 0 12 12" fill="none"><path d="M6 2v5M6 9.5v.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>`,
  fire:      `<svg width="12" height="12" viewBox="0 0 12 12" fill="none"><path d="M6 1s3 2.5 3 5a3 3 0 01-6 0c0-1.5.7-2.5 1.2-3.2.3.8 1.2 1.8 1.8 1.8.6 0 .8-1.5 0-3.6z" fill="currentColor" opacity=".9"/></svg>`,
  smoke:     `<svg width="12" height="12" viewBox="0 0 12 12" fill="none"><path d="M3 9c0-1.5 1-2 1-3.5S3 3 3 3M6 9c0-1.5 1-2 1-3.5S6 3 6 3M9 9c0-1.5 1-2 1-3.5S9 3 9 3" stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/></svg>`,
  ppe:       `<svg width="12" height="12" viewBox="0 0 12 12" fill="none"><circle cx="6" cy="4.5" r="2" stroke="currentColor" stroke-width="1.2"/><path d="M1.5 10.5c0-2.5 2-4 4.5-4s4.5 1.5 4.5 4" stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/></svg>`,
  fall:      `<svg width="12" height="12" viewBox="0 0 12 12" fill="none"><circle cx="8" cy="2.5" r="1.5" stroke="currentColor" stroke-width="1.2"/><path d="M6 5l2 1.5-1.5 3H8L9.5 7l1 1.5" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round"/><path d="M2 8.5h4" stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/></svg>`,
  intrusion: `<svg width="12" height="12" viewBox="0 0 12 12" fill="none"><circle cx="6" cy="4" r="2" stroke="currentColor" stroke-width="1.2"/><path d="M2 10c0-2.2 1.8-4 4-4s4 1.8 4 4" stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/><path d="M10 1l1 1-1 1M11 2H8" stroke="currentColor" stroke-width="1.1" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
  info:      `<svg width="12" height="12" viewBox="0 0 12 12" fill="none"><circle cx="6" cy="6" r="4.5" stroke="currentColor" stroke-width="1.2"/><path d="M6 5.5v3M6 4v-.5" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/></svg>`,
  trash:     `<svg width="12" height="12" viewBox="0 0 12 12" fill="none"><path d="M2 3h8M5 3V2h2v1M4 3v6h4V3" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
};

// ── Browser notification ───────────────────────────
const NOTIF_LABEL = {
  fire: 'Fuego Detectado', smoke: 'Humo Detectado',
  ppe: 'EPP No Cumplido', fall: 'Caída Detectada', intrusion: 'Intrusión Detectada'
};
function sendNotification(camName, type='fire') {
  if (!notifGranted) return;
  new Notification(NOTIF_LABEL[type]||'Alerta', { body: `Cámara: ${camName}` });
}

// ── Modal helpers ──────────────────────────────────
function onTypeChange() {
  const t = document.getElementById('f-type').value;
  document.getElementById('fields-webcam').style.display   = t==='webcam'  ? '' : 'none';
  document.getElementById('fields-standard').style.display = (t!=='webcam'&&t!=='custom'&&t!=='video') ? '' : 'none';
  document.getElementById('fields-custom').style.display   = t==='custom'  ? '' : 'none';
  document.getElementById('fields-video').style.display    = t==='video'   ? '' : 'none';
}

const INTRUSION_MODES = new Set(['intrusion','safety','full']);
function onDetectionModeChange() {
  const mode = document.getElementById('f-detection-mode').value;
  const show = INTRUSION_MODES.has(mode);
  document.getElementById('fields-schedule').style.display = show ? '' : 'none';
  if (!show) {
    document.getElementById('f-schedule-enabled').checked = false;
    document.getElementById('schedule-time-fields').style.display = 'none';
  }
  updateSchedulePreview();
}

function onScheduleToggle() {
  const on = document.getElementById('f-schedule-enabled').checked;
  document.getElementById('schedule-time-fields').style.display = on ? '' : 'none';
  updateSchedulePreview();
}

function updateSchedulePreview() {
  const el = document.getElementById('schedule-preview');
  if (!el) return;
  const on    = document.getElementById('f-schedule-enabled').checked;
  const start = document.getElementById('f-schedule-start').value;
  const end   = document.getElementById('f-schedule-end').value;
  if (!on) { el.textContent = ''; return; }
  const crosses = start > end;
  el.textContent = crosses
    ? `⏰ Alertará de ${start} a ${end} del día siguiente (cruza medianoche)`
    : `⏰ Alertará solo entre las ${start} y las ${end}`;
}

document.getElementById('f-schedule-start').addEventListener('change', updateSchedulePreview);
document.getElementById('f-schedule-end').addEventListener('change',   updateSchedulePreview);

function onVideoFileChange(input) {
  const f = input.files[0];
  if (!f) return;
  document.getElementById('video-file-label').textContent = f.name;
  // Reset path — will be uploaded on save
  document.getElementById('f-video-path').value = '';
}

async function detectWebcams() {
  const btn = event.currentTarget;
  const orig = btn.innerHTML;
  btn.innerHTML = `<svg width="12" height="12" viewBox="0 0 12 12" fill="none"><circle cx="5" cy="5" r="3.5" stroke="currentColor" stroke-width="1.2"/><path d="M8.5 8.5L11 11" stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/></svg> Detectando...`;
  btn.disabled = true;
  try {
    const d = await (await fetch('/api/webcams')).json();
    const s = document.getElementById('f-device-index');
    s.innerHTML = d.webcams.length
      ? d.webcams.map(i=>`<option value="${i}">Cámara ${i}${i===0?' (principal)':''}</option>`).join('')
      : '<option value="0">No se detectaron cámaras</option>';
    toast(ICO.ok, `${d.webcams.length} cámara(s) detectada(s)`, '', 'ok');
  } catch { toast(ICO.warn, 'Error al detectar cámaras', '', 'ppe'); }
  btn.innerHTML = orig; btn.disabled = false;
}

function openModal(id=null) {
  document.getElementById('modal-title').textContent = id ? 'Editar cámara' : 'Nueva cámara';
  document.getElementById('edit-id').value = id||'';
  if (id && cameraData[id]) {
    const c = cameraData[id];
    document.getElementById('f-name').value           = c.name||'';
    document.getElementById('f-type').value           = c.type||'hikvision';
    document.getElementById('f-ip').value             = c.ip||'';
    document.getElementById('f-port').value           = c.port||554;
    document.getElementById('f-user').value           = c.user||'admin';
    document.getElementById('f-password').value       = c.password||'';
    document.getElementById('f-custom-url').value     = c.custom_url||'';
    document.getElementById('f-device-index').value   = c.device_index||0;
    document.getElementById('f-detection-mode').value  = c.detection_mode||'none';
    document.getElementById('f-alert-email').value     = c.alert_email||'';
    document.getElementById('f-alert-interval').value  = c.alert_interval||15;
    // Horario
    document.getElementById('f-schedule-enabled').checked = !!c.schedule_enabled;
    document.getElementById('f-schedule-start').value     = c.schedule_start||'22:00';
    document.getElementById('f-schedule-end').value       = c.schedule_end||'06:00';
    // Video
    const vp = c.video_path||'';
    document.getElementById('f-video-path').value = vp;
    document.getElementById('video-file-label').textContent = vp ? vp.split('/').pop() : 'Haz clic para seleccionar video';
  } else {
    ['f-name','f-ip','f-password','f-custom-url','f-alert-email']
      .forEach(i=>document.getElementById(i).value='');
    document.getElementById('f-type').value           = 'webcam';
    document.getElementById('f-port').value           = 554;
    document.getElementById('f-user').value           = 'admin';
    document.getElementById('f-detection-mode').value  = 'none';
    document.getElementById('f-alert-interval').value  = 15;
    document.getElementById('f-schedule-enabled').checked = false;
    document.getElementById('f-schedule-start').value     = '22:00';
    document.getElementById('f-schedule-end').value       = '06:00';
    document.getElementById('f-video-path').value      = '';
    document.getElementById('video-file-label').textContent = 'Haz clic para seleccionar video';
  }
  onTypeChange();
  onDetectionModeChange();
  document.getElementById('modal').classList.add('active');
}
function closeModal() {
  document.getElementById('modal').classList.remove('active');
  // Resetear estado de upload de video
  document.getElementById('video-upload-progress').style.display = 'none';
  document.getElementById('video-progress-bar').style.width = '0%';
  document.getElementById('video-progress-bar').style.background = 'var(--accent)';
  document.getElementById('f-video-file').value = '';
}

async function saveCamera() {
  const editId = document.getElementById('edit-id').value;
  const type   = document.getElementById('f-type').value;

  // ── Subida de video si corresponde ────────────────
  let video_path = document.getElementById('f-video-path').value || '';
  if (type === 'video') {
    const fileInput = document.getElementById('f-video-file');
    if (fileInput.files.length > 0) {
      // Mostrar progreso
      document.getElementById('video-upload-progress').style.display = '';
      document.getElementById('video-upload-status').textContent = 'Subiendo video…';
      const bar = document.getElementById('video-progress-bar');
      bar.style.width = '30%';
      try {
        const fd = new FormData();
        fd.append('file', fileInput.files[0]);
        const r = await fetch('/api/upload_video', { method: 'POST', body: fd });
        bar.style.width = '90%';
        const d = await r.json();
        if (d.error) {
          document.getElementById('video-upload-status').textContent = 'Error: ' + d.error;
          bar.style.background = 'var(--red)';
          return;
        }
        video_path = d.path;
        document.getElementById('f-video-path').value = video_path;
        bar.style.width = '100%';
        document.getElementById('video-upload-status').textContent = '✓ Video subido: ' + d.filename;
      } catch(e) {
        document.getElementById('video-upload-status').textContent = 'Error de conexión';
        return;
      }
    }
    if (!video_path) { toast(ICO.warn,'Selecciona un archivo de video','','ppe'); return; }
  }

  const data = {
    name:           document.getElementById('f-name').value.trim(),
    type,
    ip:             document.getElementById('f-ip').value.trim(),
    port:           parseInt(document.getElementById('f-port').value)||554,
    user:           document.getElementById('f-user').value.trim(),
    password:       document.getElementById('f-password').value,
    custom_url:     document.getElementById('f-custom-url').value.trim(),
    device_index:   parseInt(document.getElementById('f-device-index').value)||0,
    video_path,
    detection_mode:   document.getElementById('f-detection-mode').value,
    alert_email:      document.getElementById('f-alert-email').value.trim(),
    alert_interval:   parseInt(document.getElementById('f-alert-interval').value)||15,
    schedule_enabled: document.getElementById('f-schedule-enabled').checked,
    schedule_start:   document.getElementById('f-schedule-start').value||'22:00',
    schedule_end:     document.getElementById('f-schedule-end').value||'06:00',
  };
  if (!data.name)                                        { toast(ICO.warn,'Ingresa un nombre','','ppe'); return; }
  if (type!=='webcam'&&type!=='custom'&&type!=='video'&&!data.ip) { toast(ICO.warn,'Ingresa la dirección IP','','ppe'); return; }
  if (type==='custom'&&!data.custom_url)                 { toast(ICO.warn,'Ingresa la URL RTSP','','ppe'); return; }
  const url    = editId ? `/api/cameras/${editId}` : '/api/cameras';
  const method = editId ? 'PUT' : 'POST';
  await fetch(url,{method,headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
  closeModal();
  toast(ICO.ok, editId ? 'Cámara actualizada' : 'Cámara agregada', data.name, 'ok');
  loadCameras();
}

async function deleteCamera(id) {
  if (!confirm(`¿Eliminar "${cameraData[id]?.name||id}"?`)) return;
  await fetch(`/api/cameras/${id}`,{method:'DELETE'});
  toast(ICO.trash, 'Cámara eliminada', '', 'info');
  loadCameras();
}

// ── Card builder ───────────────────────────────────
const MODE_CHIP = {
  fire:       '<span class="fchip mode-fire">Fuego</span>',
  smoke:      '<span class="fchip mode-smoke">Humo</span>',
  ppe:        '<span class="fchip mode-ppe">EPP</span>',
  fall:       '<span class="fchip mode-fall">Caídas</span>',
  intrusion:  '<span class="fchip mode-intrusion">Intrusión</span>',
  fire_smoke: '<span class="fchip mode-fire">Fuego</span><span class="fchip mode-smoke">Humo</span>',
  both:       '<span class="fchip mode-fire">Fuego</span><span class="fchip mode-ppe">EPP</span>',
  safety:     '<span class="fchip mode-ppe">EPP</span><span class="fchip mode-fall">Caídas</span><span class="fchip mode-intrusion">Intrusión</span>',
  full:       '<span class="fchip mode-full">Full AI</span>',
};

function alertClass(cam) {
  if (cam.fire_detected)      return ' fire-alert';
  if (cam.smoke_detected)     return ' smoke-alert';
  if (cam.ppe_violation)      return ' ppe-alert';
  if (cam.fall_detected)      return ' fall-alert';
  if (cam.intrusion_detected) return ' intrusion-alert';
  return '';
}

function buildCard(id, cam) {
  const ac        = alertClass(cam);
  const mode      = cam.detection_mode||'none';
  const addr      = cam.type==='webcam' ? 'Webcam' : (cam.ip||'Custom URL');
  const status    = cam.status||'connecting';
  const scls      = {online:'on',offline:'off',connecting:'wait'}[status]||'wait';
  const slbl      = {online:'En línea',offline:'Sin señal',connecting:'Conectando'}[status]||'Conectando';
  const typeLabel = {webcam:'Webcam',ezviz:'EZVIZ',hikvision:'Hikvision',dahua:'Dahua',custom:'RTSP'}[cam.type]||cam.type||'IP';
  const s         = v => v ? ' show' : '';
  return `
  <div class="cam-card${ac}" id="card-${id}">
    <div class="card-strip"></div>
    <div class="card-hdr">
      <div class="card-name-group">
        <div class="card-cam-icon">
          <svg width="12" height="12" viewBox="0 0 12 12" fill="none">
            <path d="M8 4.5l3-1.5v6L8 7.5M2 3.5h6a1 1 0 011 1v3a1 1 0 01-1 1H2a1 1 0 01-1-1v-3a1 1 0 011-1z"
              stroke="currentColor" stroke-width="1.1" stroke-linecap="round" stroke-linejoin="round" opacity=".7"/>
          </svg>
        </div>
        <span class="card-name">${cam.name||'Cámara'}</span>
        <span class="card-alert-tag fire-tag${s(cam.fire_detected)}"           id="fire-tag-${id}">FUEGO</span>
        <span class="card-alert-tag smoke-tag${s(cam.smoke_detected)}"         id="smoke-tag-${id}">HUMO</span>
        <span class="card-alert-tag ppe-tag${s(cam.ppe_violation)}"            id="ppe-tag-${id}">SIN EPP</span>
        <span class="card-alert-tag fall-tag${s(cam.fall_detected)}"           id="fall-tag-${id}">CAÍDA</span>
        <span class="card-alert-tag intrusion-tag${s(cam.intrusion_detected)}" id="int-tag-${id}">INTRUSIÓN</span>
      </div>
      <div class="card-btns">
        <button class="card-btn" onclick="openModal('${id}')" title="Editar">
          <svg width="11" height="11" viewBox="0 0 11 11" fill="none">
            <path d="M7.5 1.5l2 2L3 10H1V8L7.5 1.5z" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round"/>
          </svg>
        </button>
        <button class="card-btn del" onclick="deleteCamera('${id}')" title="Eliminar">
          <svg width="11" height="11" viewBox="0 0 11 11" fill="none">
            <path d="M1.5 1.5l8 8M9.5 1.5l-8 8" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/>
          </svg>
        </button>
      </div>
    </div>
    <div class="card-feed">
      <img src="/stream/${id}" alt="${cam.name||'camera'}"
        onerror="this.style.display='none';document.getElementById('ns-${id}').style.display='flex'">
      <div class="no-feed" id="ns-${id}">
        <div class="no-feed-icon">
          <svg width="20" height="20" viewBox="0 0 20 20" fill="none">
            <path d="M3 3l14 14M8.5 5H15a1.5 1.5 0 011.5 1.5V13M2 8v5.5A1.5 1.5 0 003.5 15H12"
              stroke="currentColor" stroke-width="1.2" stroke-linecap="round" opacity=".5"/>
          </svg>
        </div>
        <span>Sin señal de video</span>
      </div>
      <div class="feed-overlay fire-ov${cam.fire_detected?' active':''}"           id="fov-${id}"><span class="ov-dot"></span>FUEGO DETECTADO</div>
      <div class="feed-overlay smoke-ov${cam.smoke_detected?' active':''}"         id="sov-${id}"><span class="ov-dot"></span>HUMO DETECTADO</div>
      <div class="feed-overlay ppe-ov${cam.ppe_violation?' active':''}"            id="pov-${id}"><span class="ov-dot"></span>SIN CASCO / CHALECO</div>
      <div class="feed-overlay fall-ov${cam.fall_detected?' active':''}"           id="dov-${id}"><span class="ov-dot"></span>CAÍDA DETECTADA</div>
      <div class="feed-overlay intrusion-ov${cam.intrusion_detected?' active':''}" id="iov-${id}"><span class="ov-dot"></span>PERSONA DETECTADA</div>
      <div class="feed-status" id="st-${id}">
        <span class="fsdot ${scls}"></span>${slbl}
      </div>
    </div>
    <div class="card-ftr">
      <div class="ftr-chips">
        <span class="fchip">${typeLabel}</span>
        <span class="fchip">${addr}</span>
        ${MODE_CHIP[mode]||''}
      </div>
      ${cam.alert_email ? `<span class="fchip fchip-mail" title="${cam.alert_email}">
        <svg width="10" height="10" viewBox="0 0 10 10" fill="none">
          <rect x=".5" y="1.5" width="9" height="7" rx="1" stroke="currentColor" stroke-width="1"/>
          <path d="M.5 3.5l4.5 2.8 4.5-2.8" stroke="currentColor" stroke-width="1" stroke-linecap="round"/>
        </svg>
      </span>` : ''}
    </div>
  </div>`;
}

// ── Load cameras ───────────────────────────────────
async function loadCameras() {
  try {
    const res  = await fetch('/api/cameras');
    cameraData = await res.json();
    const ids  = Object.keys(cameraData);
    const on   = ids.filter(i=>cameraData[i].status==='online').length;
    document.getElementById('stat-total').textContent      = ids.length;
    document.getElementById('stat-online-main').textContent = on;
    document.getElementById('stat-online').textContent     = `${on} / ${ids.length}`;
    document.getElementById('sb-cam-count').textContent    = ids.length;
    document.getElementById('page-sub').textContent        = ids.length
      ? `${ids.length} cámara${ids.length!==1?'s':''} configurada${ids.length!==1?'s':''}`
      : 'Sin cámaras configuradas';
    const grid = document.getElementById('camera-grid');
    grid.innerHTML = ids.length
      ? ids.map(id => buildCard(id, cameraData[id])).join('')
      : `<div class="empty-wrap">
          <div class="empty-icon">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
              <path d="M15 10l4.553-2.276A1 1 0 0121 8.723v6.554a1 1 0 01-1.447.894L15 14M5 8h10a2 2 0 012 2v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4a2 2 0 012-2z"
                stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" opacity=".5"/>
            </svg>
          </div>
          <div class="empty-title">Sin cámaras configuradas</div>
          <div class="empty-sub">Agrega una cámara IP, EZVIZ, Hikvision, Dahua o webcam para comenzar el monitoreo</div>
          <button class="btn btn-primary" onclick="openModal()" style="margin-top:4px;font-size:.78rem">
            <svg width="12" height="12" viewBox="0 0 12 12" fill="none">
              <path d="M6 1.5v9M1.5 6h9" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>
            </svg>Nueva cámara
          </button>
        </div>`;
  } catch {}
}

// ── Refresh status ─────────────────────────────────
const ALERT_TYPES = [
  { key:'fire_detected',      tag:'fire-tag',      ov:'fov', cls:'fire-alert',      ico:ICO.fire,  toastType:'fire',      label:'¡Fuego detectado!',   notif:'fire' },
  { key:'smoke_detected',     tag:'smoke-tag',     ov:'sov', cls:'smoke-alert',     ico:ICO.warn,  toastType:'smoke',     label:'¡Humo detectado!',    notif:'smoke' },
  { key:'ppe_violation',      tag:'ppe-tag',       ov:'pov', cls:'ppe-alert',       ico:ICO.ppe,   toastType:'ppe',       label:'EPP no cumplido',     notif:'ppe' },
  { key:'fall_detected',      tag:'fall-tag',      ov:'dov', cls:'fall-alert',      ico:ICO.warn,  toastType:'fall',      label:'¡Caída detectada!',   notif:'fall' },
  { key:'intrusion_detected', tag:'int-tag',       ov:'iov', cls:'intrusion-alert', ico:ICO.info,  toastType:'intrusion', label:'Persona detectada',   notif:'intrusion' },
];

async function refreshStatus() {
  let totalAlerts=0, onlines=0;
  const counts = {};
  ALERT_TYPES.forEach(a => counts[a.key] = 0);

  for (const id of Object.keys(cameraData)) {
    try {
      const d    = await (await fetch(`/api/cameras/${id}/status`)).json();
      const card = document.getElementById(`card-${id}`);
      if (!card) continue;
      if (d.status==='online') onlines++;
      // status pill
      const st = document.getElementById(`st-${id}`);
      if (st) {
        const scls = {online:'on',offline:'off',connecting:'wait'}[d.status]||'wait';
        const slbl = {online:'En línea',offline:'Sin señal',connecting:'Conectando'}[d.status]||'Conectando';
        st.innerHTML = `<span class="fsdot ${scls}"></span>${slbl}`;
      }
      // Process each alert type
      let topAlert = null;
      for (const at of ALERT_TYPES) {
        const active  = !!d[at.key];
        const tagEl   = document.getElementById(`${at.tag}-${id}`);
        const ovEl    = document.getElementById(`${at.ov}-${id}`);
        if (active) {
          counts[at.key]++;
          totalAlerts++;
          if (!topAlert) topAlert = at;
          if (!card.classList.contains(at.cls)) {
            sendNotification(cameraData[id]?.name||id, at.notif);
            toast(at.ico, at.label, cameraData[id]?.name||id, at.toastType, 6000);
          }
          if (tagEl) tagEl.classList.add('show');
          if (ovEl)  ovEl.classList.add('active');
        } else {
          if (tagEl) tagEl.classList.remove('show');
          if (ovEl)  ovEl.classList.remove('active');
        }
      }
      // Update card border class
      ALERT_TYPES.forEach(a => card.classList.remove(a.cls));
      if (topAlert) card.classList.add(topAlert.cls);
    } catch {}
  }
  const total = Object.keys(cameraData).length;
  document.getElementById('stat-online-main').textContent   = onlines;
  document.getElementById('stat-online').textContent        = `${onlines} / ${total}`;
  document.getElementById('sb-alert-count').textContent     = totalAlerts;
  document.getElementById('stat-active-alerts').textContent = totalAlerts;
  const nd = document.getElementById('notif-dot');
  if (nd) nd.style.display = totalAlerts ? 'block' : 'none';
}

// ── Refresh alerts panel ───────────────────────────
async function refreshAlerts() {
  try {
    const data = await (await fetch('/api/alerts')).json();
    const list = document.getElementById('alerts-list');
    const cnt  = document.getElementById('ap-count');
    alertsCount = data.length;
    document.getElementById('sb-alert-count').textContent = alertsCount;
    cnt.textContent   = alertsCount;
    cnt.style.display = alertsCount ? 'inline-flex' : 'none';
    if (!data.length) {
      list.innerHTML = `<div class="ap-empty">
        <div class="ap-empty-icon">
          <svg width="20" height="20" viewBox="0 0 20 20" fill="none">
            <path d="M10 2C7.24 2 5 4.24 5 7v4L3 13h14l-2-2V7c0-2.76-2.24-5-5-5z"
              stroke="currentColor" stroke-width="1.2" stroke-linejoin="round" opacity=".4"/>
          </svg>
        </div>
        <div class="ap-empty-text">Sin alertas registradas</div>
      </div>`;
      return;
    }
    list.innerHTML = data.map(a => {
      const p = a.alert_type==='ppe';
      return `<div class="a-item${p?' ppe':''}">
        <div class="a-item-top">
          <span class="a-cam">${a.cam_name}</span>
          <span class="a-type ${p?'ppe':'fire'}">${p?'EPP':'FUEGO'}</span>
        </div>
        <div class="a-time">${a.timestamp}</div>
        <div class="a-path">${a.photo}</div>
      </div>`;
    }).join('');
  } catch {}
}

// ── Refresh AI detector badges ─────────────────────
async function refreshDetectorStatus() {
  try {
    const d = await (await fetch('/api/detector/status')).json();
    const upd = (elId, ready, status) => {
      const el = document.getElementById(elId);
      if (!el) return;
      const cls = ready
        ? 'ready'
        : (status?.startsWith('error') ? 'error' : 'loading');
      el.className = `ai-tag ${cls}`;
    };
    upd('fire-badge',      d.fire_ready,      d.fire_status);
    upd('smoke-badge',     d.smoke_ready,     d.smoke_status);
    upd('ppe-badge',       d.ppe_ready,       d.ppe_status);
    upd('fall-badge',      d.fall_ready,      d.fall_status);
    upd('intrusion-badge', d.intrusion_ready, d.intrusion_status);
  } catch {}
}

function toggleAlerts() {
  alertsOpen = !alertsOpen;
  document.getElementById('alerts-panel').classList.toggle('open', alertsOpen);
  if (alertsOpen) refreshAlerts();
}

// ── SMTP ───────────────────────────────────────────
async function openSmtp() {
  const d = await (await fetch('/api/smtp')).json();
  document.getElementById('s-enabled').checked = !!d.enabled;
  document.getElementById('s-host').value       = d.host||'smtp.gmail.com';
  document.getElementById('s-port').value       = d.port||587;
  document.getElementById('s-user').value       = d.user||'';
  document.getElementById('s-password').value   = d.password||'';
  document.getElementById('s-tls').checked      = d.use_tls!==false;
  document.getElementById('s-test-result').textContent = '';
  document.getElementById('smtp-modal').classList.add('active');
}
function closeSmtp() { document.getElementById('smtp-modal').classList.remove('active'); }

async function saveSmtp() {
  const data = {
    enabled:  document.getElementById('s-enabled').checked,
    host:     document.getElementById('s-host').value.trim(),
    port:     parseInt(document.getElementById('s-port').value)||587,
    user:     document.getElementById('s-user').value.trim(),
    password: document.getElementById('s-password').value,
    use_tls:  document.getElementById('s-tls').checked,
  };
  await fetch('/api/smtp',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
  closeSmtp();
  refreshSmtpBadge();
  toast(ICO.ok, 'Configuración SMTP guardada', '', 'ok');
}

async function sendTestEmail() {
  const recipient = document.getElementById('s-test-email').value.trim();
  const res       = document.getElementById('s-test-result');
  if (!recipient) { res.style.color='#f87171'; res.textContent='Ingresa un correo de destino.'; return; }
  res.style.color='var(--t3)'; res.textContent='Enviando correo de prueba...';
  const data = {
    enabled:  document.getElementById('s-enabled').checked,
    host:     document.getElementById('s-host').value.trim(),
    port:     parseInt(document.getElementById('s-port').value)||587,
    user:     document.getElementById('s-user').value.trim(),
    password: document.getElementById('s-password').value,
    use_tls:  document.getElementById('s-tls').checked,
  };
  await fetch('/api/smtp',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
  const r = await (await fetch('/api/smtp/test',{
    method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({recipient})
  })).json();
  if (r.error) { res.style.color='#f87171'; res.textContent=`Error: ${r.error}`; }
  else         { res.style.color='#34d399'; res.textContent=`Enviado a ${recipient}. Revisa tu bandeja en unos segundos.`; }
}

async function refreshSmtpBadge() {
  try {
    const d  = await (await fetch('/api/smtp')).json();
    const btn = document.getElementById('smtp-btn');
    const on  = d.enabled && d.user;
    if (on) btn.classList.add('smtp-active');
    else    btn.classList.remove('smtp-active');
  } catch {}
}

// ── Cambiar contraseña ─────────────────────────────
function openChangePassword() {
  ['pwd-current','pwd-new','pwd-confirm'].forEach(id=>document.getElementById(id).value='');
  document.getElementById('pwd-result').textContent = '';
  document.getElementById('pwd-modal').classList.add('active');
}
function closeChangePassword() { document.getElementById('pwd-modal').classList.remove('active'); }

async function saveChangePassword() {
  const current  = document.getElementById('pwd-current').value;
  const newPwd   = document.getElementById('pwd-new').value;
  const confirm  = document.getElementById('pwd-confirm').value;
  const res      = document.getElementById('pwd-result');
  if (!current || !newPwd) { res.style.color='#f87171'; res.textContent='Completa todos los campos.'; return; }
  if (newPwd !== confirm)  { res.style.color='#f87171'; res.textContent='Las contraseñas no coinciden.'; return; }
  if (newPwd.length < 6)   { res.style.color='#f87171'; res.textContent='Mínimo 6 caracteres.'; return; }
  const r = await (await fetch('/api/auth/change-password',{
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({current_password: current, new_password: newPwd})
  })).json();
  if (r.error) { res.style.color='#f87171'; res.textContent=r.error; }
  else { closeChangePassword(); toast(ICO.ok,'Contraseña actualizada','','ok'); }
}

// ── WhatsApp ───────────────────────────────────────
async function openWhatsapp() {
  const d = await (await fetch('/api/whatsapp')).json();
  document.getElementById('wa-enabled').checked = !!d.enabled;
  document.getElementById('wa-phone').value     = d.phone||'';
  document.getElementById('wa-apikey').value    = d.apikey||'';
  document.getElementById('wa-cooldown').value  = d.cooldown||15;
  document.getElementById('wa-test-result').textContent = '';
  document.getElementById('whatsapp-modal').classList.add('active');
}
function closeWhatsapp() { document.getElementById('whatsapp-modal').classList.remove('active'); }

async function saveWhatsapp() {
  const data = {
    enabled:  document.getElementById('wa-enabled').checked,
    phone:    document.getElementById('wa-phone').value.trim(),
    apikey:   document.getElementById('wa-apikey').value.trim(),
    cooldown: parseInt(document.getElementById('wa-cooldown').value)||15,
  };
  await fetch('/api/whatsapp',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
  closeWhatsapp();
  refreshWhatsappBadge();
  toast(ICO.ok, 'Configuración WhatsApp guardada', '', 'ok');
}

async function testWhatsapp() {
  const data = {
    enabled: true,
    phone:   document.getElementById('wa-phone').value.trim(),
    apikey:  document.getElementById('wa-apikey').value.trim(),
    cooldown: 0,
  };
  await fetch('/api/whatsapp',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
  const res = document.getElementById('wa-test-result');
  res.style.color = 'var(--t3)';
  res.textContent = 'Enviando mensaje de prueba…';
  try {
    const r = await (await fetch('/api/whatsapp/test',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'})).json();
    if (r.ok) { res.style.color='#25d366'; res.textContent='✓ Mensaje enviado — revisa tu WhatsApp'; }
    else       { res.style.color='#f87171'; res.textContent='✗ ' + r.message; }
  } catch(e) { res.style.color='#f87171'; res.textContent='Error: ' + e; }
}

async function refreshWhatsappBadge() {
  try {
    const d   = await (await fetch('/api/whatsapp')).json();
    const on  = d.enabled && d.phone && d.apikey;
    const dot = document.getElementById('wa-sb-dot');
    if (dot) dot.style.display = on ? '' : 'none';
  } catch {}
}

// ── Fracttal IoT ───────────────────────────────────
async function openFracttal() {
  const d = await (await fetch('/api/fracttal')).json();
  document.getElementById('fr-enabled').checked        = !!d.enabled;
  document.getElementById('fr-api-url').value          = d.api_url||'https://box.fracttal.com/iot/advantech/io_log';
  document.getElementById('fr-user').value             = d.user||'';
  document.getElementById('fr-password').value         = d.password||'';
  document.getElementById('fr-mac').value              = d.mac||'00:00:00:00:00:01';
  document.getElementById('fr-uid').value              = d.uid||'FRACTTAL_X/00:00:00:00:00:01';
  document.getElementById('fr-alarm-cooldown').value   = d.alarm_cooldown||30;
  document.getElementById('fr-normal-interval').value  = d.normal_interval||15;
  document.getElementById('fr-test-result').textContent = '';
  document.getElementById('fr-last-status').textContent = 'Último envío: ' + (d.last_status||'—');
  document.getElementById('fracttal-modal').classList.add('active');
}
function closeFracttal() {
  document.getElementById('fracttal-modal').classList.remove('active');
}

async function saveFracttal() {
  const data = {
    enabled:         document.getElementById('fr-enabled').checked,
    api_url:         document.getElementById('fr-api-url').value.trim(),
    user:            document.getElementById('fr-user').value.trim(),
    password:        document.getElementById('fr-password').value,
    mac:             document.getElementById('fr-mac').value.trim(),
    uid:             document.getElementById('fr-uid').value.trim(),
    alarm_cooldown:  parseInt(document.getElementById('fr-alarm-cooldown').value)||30,
    normal_interval: parseInt(document.getElementById('fr-normal-interval').value)||15,
  };
  await fetch('/api/fracttal',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
  closeFracttal();
  refreshFracttalBadge();
  toast(ICO.ok, 'Integración Fracttal guardada', '', 'ok');
}

async function testFracttal() {
  // Guardar primero los datos del form sin cerrar el modal
  const data = {
    enabled:         true,
    api_url:         document.getElementById('fr-api-url').value.trim(),
    user:            document.getElementById('fr-user').value.trim(),
    password:        document.getElementById('fr-password').value,
    mac:             document.getElementById('fr-mac').value.trim(),
    uid:             document.getElementById('fr-uid').value.trim(),
    alarm_cooldown:  parseInt(document.getElementById('fr-alarm-cooldown').value)||30,
    normal_interval: parseInt(document.getElementById('fr-normal-interval').value)||15,
  };
  await fetch('/api/fracttal',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
  const res = document.getElementById('fr-test-result');
  res.style.color = 'var(--t3)';
  res.textContent = 'Enviando PE=0 de prueba…';
  try {
    const r = await (await fetch('/api/fracttal/test',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'})).json();
    if (r.ok) {
      res.style.color = '#34d399';
      res.textContent = '✓ Conexión exitosa — ' + r.message;
    } else {
      res.style.color = '#f87171';
      res.textContent = '✗ Error: ' + r.message;
    }
  } catch(e) {
    res.style.color = '#f87171';
    res.textContent = 'Error de conexión: ' + e;
  }
}

async function refreshFracttalBadge() {
  try {
    const d     = await (await fetch('/api/fracttal')).json();
    const on    = d.enabled && d.user;
    const dot   = document.getElementById('fracttal-sb-dot');
    const tbDot = document.getElementById('fracttal-dot');
    const tbBtn = document.getElementById('fracttal-btn');
    if (dot)   dot.style.display = on ? '' : 'none';
    if (tbDot) tbDot.style.background = on ? 'var(--green)' : 'var(--t4)';
    if (tbDot && on) tbDot.style.boxShadow = '0 0 4px var(--green)';
    if (tbBtn) {
      if (on) tbBtn.classList.add('smtp-active');
      else    tbBtn.classList.remove('smtp-active');
    }
  } catch {}
}

// ── Parámetros IA ─────────────────────────────────
async function openModelParams() {
  try {
    const d = await (await fetch('/api/model-params')).json();
    const setConf = (id, valId, v) => {
      const el = document.getElementById(id);
      const pct = Math.round(v * 100);
      el.value = pct;
      document.getElementById(valId).textContent = pct;
    };
    const setImgsz = (id, v) => {
      const sel = document.getElementById(id);
      for (let o of sel.options) if (parseInt(o.value) === v) { o.selected = true; break; }
    };
    setConf('ai-fire-conf',  'fire-conf-val',  d.fire?.conf  ?? 0.35);
    setConf('ai-smoke-conf', 'smoke-conf-val', d.smoke?.conf ?? 0.45);
    setConf('ai-ppe-conf',   'ppe-conf-val',   d.ppe?.conf   ?? 0.55);
    setConf('ai-fall-conf',  'fall-conf-val',  d.fall?.conf  ?? 0.55);
    setConf('ai-intr-conf',  'intr-conf-val',  d.intrusion?.conf ?? 0.45);
    setImgsz('ai-fire-imgsz',  d.fire?.imgsz  ?? 640);
    setImgsz('ai-smoke-imgsz', d.smoke?.imgsz ?? 416);
    setImgsz('ai-ppe-imgsz',   d.ppe?.imgsz   ?? 416);
    setImgsz('ai-fall-imgsz',  d.fall?.imgsz  ?? 416);
    setImgsz('ai-intr-imgsz',  d.intrusion?.imgsz ?? 416);
    document.getElementById('ai-detect-every').value  = d.general?.detect_every  ?? 3;
    document.getElementById('ai-consec-needed').value = d.general?.consec_needed ?? 3;
  } catch(e) { console.warn('openModelParams error', e); }
  document.getElementById('ai-params-modal').classList.add('active');
}
function closeModelParams() {
  document.getElementById('ai-params-modal').classList.remove('active');
}
async function saveModelParams() {
  const getConf  = id => parseFloat(document.getElementById(id).value) / 100;
  const getImgsz = id => parseInt(document.getElementById(id).value);
  const payload = {
    fire:      { conf: getConf('ai-fire-conf'),  imgsz: getImgsz('ai-fire-imgsz') },
    smoke:     { conf: getConf('ai-smoke-conf'), imgsz: getImgsz('ai-smoke-imgsz') },
    ppe:       { conf: getConf('ai-ppe-conf'),   imgsz: getImgsz('ai-ppe-imgsz') },
    fall:      { conf: getConf('ai-fall-conf'),  imgsz: getImgsz('ai-fall-imgsz') },
    intrusion: { conf: getConf('ai-intr-conf'),  imgsz: getImgsz('ai-intr-imgsz') },
    general:   {
      detect_every:  parseInt(document.getElementById('ai-detect-every').value),
      consec_needed: parseInt(document.getElementById('ai-consec-needed').value),
    },
  };
  try {
    const r = await fetch('/api/model-params', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify(payload)
    });
    const d = await r.json();
    if (d.ok) {
      toast(ICO.ok, 'Parámetros guardados', 'Los modelos usarán los nuevos valores en el próximo frame', 'success');
      closeModelParams();
    } else {
      toast(ICO.warn, 'Error al guardar', '', 'warn');
    }
  } catch(e) {
    toast(ICO.warn, 'Error de red', e.message, 'error');
  }
}

// ── Click-outside to close modals ─────────────────
['modal','smtp-modal','whatsapp-modal','fracttal-modal','pwd-modal','ai-params-modal'].forEach(mid=>{
  document.getElementById(mid).addEventListener('click', e=>{
    if (e.target===document.getElementById(mid))
      document.getElementById(mid).classList.remove('active');
  });
});

// ── Keyboard shortcuts ─────────────────────────────
document.addEventListener('keydown', e=>{
  if (e.key==='Escape') {
    document.getElementById('modal').classList.remove('active');
    document.getElementById('smtp-modal').classList.remove('active');
    document.getElementById('whatsapp-modal').classList.remove('active');
    document.getElementById('fracttal-modal').classList.remove('active');
    document.getElementById('pwd-modal').classList.remove('active');
    document.getElementById('ai-params-modal').classList.remove('active');
    if (alertsOpen) toggleAlerts();
  }
  if ((e.metaKey||e.ctrlKey) && e.key==='k') { e.preventDefault(); openModal(); }
});

// ── Boot ───────────────────────────────────────────
loadCameras();
refreshSmtpBadge();
refreshWhatsappBadge();
refreshFracttalBadge();
refreshDetectorStatus();
setInterval(refreshStatus,         3000);
setInterval(refreshAlerts,         5000);
setInterval(refreshDetectorStatus, 10000);
setInterval(loadCameras,       600000);   // recarga completa cada 10 minutos
</script>
</body>
</html>
"""

# ── Arranque ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  Camera Manager — Fire & PPE Detection")
    print("=" * 55)
    print("\nAbre en tu navegador: http://localhost:5000\n")
    print("Fotos de alertas:    ./fire_photos/")
    print("Grabaciones:         ./fire_recordings/")
    print("\nPara detener: Ctrl + C\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
