#!/usr/bin/env python3
"""
FracttalVision — Portal Cautivo WiFi
=====================================
Al arrancar la Raspberry Pi:
  1. Crea un hotspot "FracttalVision-Setup"
  2. Sirve un portal web en 192.168.4.1
  3. Si nadie se conecta en 5 min → conecta a la red guardada y termina
  4. Si alguien abre el portal → puede ver estado WiFi actual y conectarse a
     una red nueva con contraseña
  5. Guarda credenciales y levanta la red → termina el portal

Requiere (instalado vía apt):
  sudo apt install -y dnsmasq hostapd python3-flask
  sudo systemctl disable dnsmasq hostapd  # los maneja este script

Uso standalone:
  sudo python3 wifi_portal.py
"""

import os
import sys
import time
import json
import socket
import signal
import threading
import subprocess
from pathlib import Path
from flask import Flask, request, jsonify, redirect

# ─── Pin GPIO para activar el portal ─────────────────────────────────────────
PORTAL_GPIO_PIN = 17   # GPIO 17 = pin físico 11 — conectar a 3.3V para activar portal

# ─── Configuración ────────────────────────────────────────────────────────────
SSID_PORTAL     = "FracttalVision-Setup"
PORTAL_PASSWORD = "fracttal123"          # contraseña del hotspot de configuración
PORTAL_IP       = "192.168.4.1"
PORTAL_PORT     = 8080
TIMEOUT_SECS    = 60                     # 1 minuto sin conexión → pasar a modo normal
CREDS_FILE      = Path("/etc/fracttalvision/wifi_creds.json")
LAST_IP_FILE    = Path("/etc/fracttalvision/last_ip.json")
IFACE           = "wlan0"               # interfaz WiFi

# ─── App Flask ────────────────────────────────────────────────────────────────
app = Flask(__name__)

portal_state = {
    "connected":    False,   # alguien se conectó al portal
    "done":         False,   # usuario guardó credenciales
    "timeout":      False,   # se agotó el tiempo
    "saved_ssid":   "",
    "saved_ip":     "",
    "last_seen":    0.0,     # timestamp del último request recibido
}

# ─── HTML del portal ──────────────────────────────────────────────────────────
PORTAL_HTML = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>FracttalVision — Configuración WiFi</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background: #0a0f1e;
    color: #e2e8f0;
    min-height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 20px;
  }
  .card {
    background: #111827;
    border: 1px solid #1e293b;
    border-radius: 16px;
    padding: 32px;
    width: 100%;
    max-width: 420px;
    box-shadow: 0 25px 50px rgba(0,0,0,.5);
  }
  .logo {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 24px;
  }
  .logo svg { color: #34d399; }
  .logo-text { font-size: 1.1rem; font-weight: 700; color: #f1f5f9; }
  .logo-sub  { font-size: .72rem; color: #64748b; margin-top: 1px; }
  h2 { font-size: 1rem; font-weight: 600; margin-bottom: 20px; color: #94a3b8; border-bottom: 1px solid #1e293b; padding-bottom: 12px; }
  .info-box {
    background: #0d1424;
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 14px;
    margin-bottom: 20px;
    font-size: .8rem;
  }
  .info-row { display: flex; justify-content: space-between; padding: 4px 0; }
  .info-label { color: #64748b; }
  .info-value { color: #34d399; font-weight: 600; font-family: monospace; }
  .info-value.na { color: #475569; }
  label { display: block; font-size: .78rem; color: #94a3b8; margin-bottom: 5px; margin-top: 14px; }
  input {
    width: 100%;
    background: #0d1424;
    border: 1px solid #1e293b;
    border-radius: 8px;
    padding: 10px 12px;
    color: #f1f5f9;
    font-size: .85rem;
    outline: none;
    transition: border-color .2s;
  }
  input:focus { border-color: #34d399; }
  .networks { margin-top: 6px; }
  .net-item {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 8px 10px;
    border: 1px solid #1e293b;
    border-radius: 8px;
    margin-bottom: 5px;
    cursor: pointer;
    transition: background .15s;
    font-size: .82rem;
  }
  .net-item:hover { background: #1e293b; }
  .net-item.selected { border-color: #34d399; background: rgba(52,211,153,.08); }
  .signal { font-size: .7rem; color: #475569; margin-left: auto; }
  .btn {
    display: block;
    width: 100%;
    margin-top: 18px;
    padding: 12px;
    background: #34d399;
    color: #0a0f1e;
    border: none;
    border-radius: 9px;
    font-size: .88rem;
    font-weight: 700;
    cursor: pointer;
    transition: background .2s;
  }
  .btn:hover { background: #2dd4bf; }
  .btn:disabled { background: #1e293b; color: #475569; cursor: not-allowed; }
  .btn-scan {
    width: auto;
    padding: 6px 14px;
    font-size: .75rem;
    margin-top: 8px;
    background: transparent;
    border: 1px solid #334155;
    color: #94a3b8;
    border-radius: 7px;
    cursor: pointer;
  }
  .btn-scan:hover { border-color: #34d399; color: #34d399; }
  #status-msg {
    margin-top: 14px;
    padding: 12px;
    border-radius: 9px;
    font-size: .8rem;
    display: none;
    text-align: center;
  }
  .msg-ok    { background: rgba(52,211,153,.12); color: #34d399; border: 1px solid rgba(52,211,153,.3); }
  .msg-err   { background: rgba(239,68,68,.12);  color: #f87171; border: 1px solid rgba(239,68,68,.3); }
  .msg-info  { background: rgba(99,102,241,.12); color: #a5b4fc; border: 1px solid rgba(99,102,241,.3); }
  .spinner { display: inline-block; animation: spin .8s linear infinite; margin-right: 6px; }
  @keyframes spin { to { transform: rotate(360deg); } }
  .scan-list { max-height: 180px; overflow-y: auto; margin-top: 6px; }
</style>
</head>
<body>
<div class="card">
  <div class="logo">
    <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
      <path d="M2 8.5C5.5 5 9.5 3 12 3s6.5 2 10 5.5"/>
      <path d="M5 11.5C7.5 9 9.8 8 12 8s4.5 1 7 3.5"/>
      <path d="M8 14.5C9.5 13 10.8 12.5 12 12.5s2.5.5 4 2"/>
      <circle cx="12" cy="18" r="1.5" fill="currentColor"/>
    </svg>
    <div>
      <div class="logo-text">FracttalVision</div>
      <div class="logo-sub">Configuración de red</div>
    </div>
  </div>

  <h2>Estado actual</h2>
  <div class="info-box">
    <div class="info-row">
      <span class="info-label">Red WiFi</span>
      <span class="info-value" id="cur-ssid">—</span>
    </div>
    <div class="info-row">
      <span class="info-label">IP asignada</span>
      <span class="info-value" id="cur-ip">—</span>
    </div>
    <div class="info-row">
      <span class="info-label">Estado</span>
      <span class="info-value" id="cur-status">Cargando...</span>
    </div>
  </div>

  <div id="saved-section" style="display:none">
    <h2>Red configurada</h2>
    <div class="info-box">
      <div class="info-row">
        <span class="info-label">Red guardada</span>
        <span class="info-value" id="saved-ssid">—</span>
      </div>
      <div class="info-row">
        <span class="info-label">Contraseña</span>
        <span class="info-value" id="saved-password" style="font-family:monospace;letter-spacing:1px">—</span>
      </div>
    </div>
  </div>

  <h2>Conectar a red WiFi</h2>

  <div>
    <label>Redes disponibles</label>
    <div class="scan-list" id="net-list">
      <div style="color:#475569;font-size:.78rem;padding:8px">Escaneando...</div>
    </div>
    <button class="btn-scan" onclick="scanNetworks()">
      ↺ Actualizar lista
    </button>
  </div>

  <label>Red WiFi (SSID)</label>
  <input type="text" id="ssid" placeholder="Nombre de la red" autocomplete="off">

  <label>Contraseña</label>
  <input type="password" id="password" placeholder="Contraseña WiFi" autocomplete="new-password">

  <button class="btn" id="connect-btn" onclick="connectWifi()">Conectar y guardar</button>

  <div id="status-msg"></div>
</div>

<script>
let selectedSsid = '';

// Heartbeat — avisa al servidor cada 10s que el usuario sigue en el portal
setInterval(() => fetch('/api/ping').catch(() => {}), 10000);

async function loadStatus() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    document.getElementById('cur-ssid').textContent   = d.ssid   || '—';
    document.getElementById('cur-ip').textContent     = d.ip     || '—';
    document.getElementById('cur-status').textContent = d.status || '—';
    if (d.saved_ssid) {
      document.getElementById('saved-ssid').textContent     = d.saved_ssid;
      document.getElementById('saved-password').textContent = d.saved_password || '—';
      document.getElementById('saved-section').style.display = 'block';
    }
  } catch(e) {
    document.getElementById('cur-status').textContent = 'Error';
  }
}

async function scanNetworks() {
  const list = document.getElementById('net-list');
  list.innerHTML = '<div style="color:#475569;font-size:.78rem;padding:8px">Escaneando...</div>';
  try {
    const r = await fetch('/api/scan');
    const d = await r.json();
    if (!d.networks || d.networks.length === 0) {
      list.innerHTML = '<div style="color:#475569;font-size:.78rem;padding:8px">No se encontraron redes</div>';
      return;
    }
    list.innerHTML = '';
    d.networks.forEach(net => {
      const div = document.createElement('div');
      div.className = 'net-item' + (net.ssid === selectedSsid ? ' selected' : '');
      div.innerHTML = `
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <path d="M1.5 8.5C5 5 9 3 12 3s7 2 10.5 5.5"/><path d="M4.5 11.5C7 9 9.5 8 12 8s5 1 7.5 3.5"/>
          <path d="M7.5 14.5C9 13 10.5 12.5 12 12.5s3 .5 4.5 2"/><circle cx="12" cy="18" r="1.5" fill="currentColor"/>
        </svg>
        <span>${net.ssid}</span>
        ${net.secured ? '<svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="#64748b" stroke-width="2"><rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg>' : ''}
        <span class="signal">${net.signal}%</span>`;
      div.onclick = () => {
        document.querySelectorAll('.net-item').forEach(el => el.classList.remove('selected'));
        div.classList.add('selected');
        selectedSsid = net.ssid;
        document.getElementById('ssid').value = net.ssid;
      };
      list.appendChild(div);
    });
  } catch(e) {
    list.innerHTML = '<div style="color:#f87171;font-size:.78rem;padding:8px">Error al escanear</div>';
  }
}

async function connectWifi() {
  const ssid = document.getElementById('ssid').value.trim();
  const pwd  = document.getElementById('password').value;
  const btn  = document.getElementById('connect-btn');
  const msg  = document.getElementById('status-msg');

  if (!ssid) { showMsg('Ingresa el nombre de la red', 'err'); return; }

  btn.disabled = true;
  btn.innerHTML = '<span class="spinner">↻</span> Conectando...';
  showMsg('Conectando a ' + ssid + '...', 'info');

  try {
    const r = await fetch('/api/connect', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ ssid, password: pwd })
    });
    const d = await r.json();
    if (d.ok) {
      document.querySelector('.card').innerHTML = `
        <div style="text-align:center;padding:40px 20px">
          <div style="color:#34d399;font-size:3rem;margin-bottom:16px">✓</div>
          <div style="font-size:1.1rem;font-weight:700;color:#f1f5f9;margin-bottom:8px">Conectado</div>
          <div style="font-size:.9rem;color:#34d399">${ssid}</div>
        </div>`;

      btn.innerHTML = '✓ Guardado';
    } else {
      showMsg('✗ Error: ' + (d.error || 'No se pudo conectar'), 'err');
      btn.disabled = false;
      btn.innerHTML = 'Conectar y guardar';
    }
  } catch(e) {
    showMsg('Error de comunicación', 'err');
    btn.disabled = false;
    btn.innerHTML = 'Conectar y guardar';
  }
}

function showMsg(text, type) {
  const el = document.getElementById('status-msg');
  el.className = 'status-msg msg-' + type;
  el.innerHTML = text;
  el.style.display = 'block';
}

loadStatus();
scanNetworks();
</script>
</body>
</html>"""


# ─── Helpers de red ──────────────────────────────────────────────────────────

def run(cmd, check=False, capture=True):
    """Ejecuta un comando de shell."""
    try:
        r = subprocess.run(cmd, shell=True, capture_output=capture, text=True, timeout=30)
        return r.stdout.strip(), r.returncode
    except Exception as e:
        return str(e), 1


def get_current_wifi():
    """Retorna (ssid, ip) de la conexión WiFi activa."""
    ssid_out, _ = run(f"iwgetid {IFACE} --raw")
    ssid = ssid_out.strip() or None

    ip_out, _ = run(f"ip -4 addr show {IFACE}")
    ip = None
    for line in ip_out.splitlines():
        line = line.strip()
        if line.startswith("inet "):
            ip = line.split()[1].split("/")[0]
            break
    return ssid, ip


def scan_networks():
    """Escanea redes WiFi disponibles con nmcli."""
    out, code = run("nmcli -t -f SSID,SIGNAL,SECURITY dev wifi list --rescan yes")
    networks = []
    seen = set()
    for line in out.splitlines():
        parts = line.split(":")
        if len(parts) >= 3:
            ssid   = parts[0].strip()
            signal = parts[1].strip()
            sec    = parts[2].strip()
            if ssid and ssid not in seen and ssid != SSID_PORTAL:
                seen.add(ssid)
                networks.append({
                    "ssid":    ssid,
                    "signal":  int(signal) if signal.isdigit() else 0,
                    "secured": sec not in ("", "--"),
                })
    networks.sort(key=lambda x: x["signal"], reverse=True)
    return networks[:15]


def save_credentials(ssid, password):
    """Guarda credenciales WiFi en archivo JSON."""
    CREDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CREDS_FILE, "w") as f:
        json.dump({"ssid": ssid, "password": password}, f)
    os.chmod(CREDS_FILE, 0o600)


def load_credentials():
    """Carga credenciales guardadas."""
    if CREDS_FILE.exists():
        try:
            with open(CREDS_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return None


def connect_to_wifi(ssid, password):
    """Conecta a una red WiFi usando nmcli — baja el hotspot primero."""
    # Bajar hotspot para liberar wlan0
    run(f'nmcli con down "{SSID_PORTAL}"')
    time.sleep(2)

    # Eliminar conexión previa si existe
    run(f'nmcli con delete "{ssid}"')
    time.sleep(1)

    if password:
        cmd = f'nmcli dev wifi connect "{ssid}" password "{password}" ifname {IFACE}'
    else:
        cmd = f'nmcli dev wifi connect "{ssid}" ifname {IFACE}'

    out, code = run(cmd)
    if code == 0:
        time.sleep(4)
        _, ip = get_current_wifi()
        return True, ip
    print(f"[Portal] nmcli error: {out}")
    return False, None


def save_last_ip():
    """Guarda la IP y SSID actuales antes de levantar el hotspot."""
    ssid, ip = get_current_wifi()
    if ip and ssid and ssid != SSID_PORTAL:
        LAST_IP_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LAST_IP_FILE, "w") as f:
            json.dump({"ssid": ssid, "ip": ip}, f)
        print(f"[Portal] IP guardada: {ssid} → {ip}")


def load_last_ip():
    """Carga la última IP conocida."""
    if LAST_IP_FILE.exists():
        try:
            with open(LAST_IP_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def start_hotspot():
    """Crea el hotspot con nmcli."""
    save_last_ip()  # guardar IP actual antes de cambiar modo
    print(f"[Portal] Creando hotspot '{SSID_PORTAL}'...")
    # Eliminar si ya existe
    run(f'nmcli con delete "{SSID_PORTAL}"')
    cmd = (
        f'nmcli con add type wifi ifname {IFACE} con-name "{SSID_PORTAL}" '
        f'autoconnect no ssid "{SSID_PORTAL}" '
        f'mode ap '
        f'ipv4.method shared '
        f'ipv4.addresses {PORTAL_IP}/24 '
        f'wifi-sec.key-mgmt wpa-psk '
        f'wifi-sec.psk "{PORTAL_PASSWORD}"'
    )
    out, code = run(cmd)
    if code != 0:
        print(f"[Portal] Error creando hotspot: {out}")
        return False

    out2, code2 = run(f'nmcli con up "{SSID_PORTAL}"')
    if code2 != 0:
        print(f"[Portal] Error activando hotspot: {out2}")
        return False

    # Esperar a que la interfaz tenga IP
    for _ in range(15):
        time.sleep(1)
        out3, _ = run(f"ip -4 addr show {IFACE}")
        if "192.168.4." in out3 or "inet " in out3:
            break

    print(f"[Portal] Hotspot activo — SSID: {SSID_PORTAL} / Pass: {PORTAL_PASSWORD}")
    return True


def stop_hotspot():
    """Detiene el hotspot."""
    run(f'nmcli con down "{SSID_PORTAL}"')
    run(f'nmcli con delete "{SSID_PORTAL}"')
    print("[Portal] Hotspot detenido.")


def setup_dns_redirect():
    """Redirige todo el DNS al portal usando dnsmasq temporal."""
    conf = f"""
interface={IFACE}
dhcp-range=192.168.4.10,192.168.4.100,255.255.255.0,12h
address=/#/{PORTAL_IP}
no-resolv
log-queries
"""
    try:
        Path("/tmp/portal-dnsmasq.conf").write_text(conf)
        run("pkill -f 'dnsmasq.*portal' 2>/dev/null")
        run(f"dnsmasq --conf-file=/tmp/portal-dnsmasq.conf --pid-file=/tmp/portal-dnsmasq.pid")
        print("[Portal] dnsmasq activo — DNS redirect a portal")
    except Exception as e:
        print(f"[Portal] dnsmasq no disponible ({e}) — sin redirect DNS")


def stop_dns_redirect():
    try:
        pid_file = Path("/tmp/portal-dnsmasq.pid")
        if pid_file.exists():
            pid = pid_file.read_text().strip()
            run(f"kill {pid}")
        run("pkill -f 'dnsmasq.*portal-dnsmasq'")
    except Exception:
        pass


# ─── Rutas Flask ─────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
@app.route("/hotspot-detect.html", methods=["GET"])
@app.route("/generate_204", methods=["GET"])
@app.route("/ncsi.txt", methods=["GET"])
@app.route("/connecttest.txt", methods=["GET"])
def index():
    portal_state["connected"] = True
    portal_state["last_seen"] = time.time()
    return PORTAL_HTML


@app.route("/api/status")
def api_status():
    ssid, ip = get_current_wifi()
    last  = load_last_ip()
    creds = load_credentials()
    if ssid and ssid != SSID_PORTAL:
        status = "Conectado"
    else:
        ssid   = last.get("ssid") or ssid
        ip     = last.get("ip")   or ip
        status = "Última conexión conocida" if last else "Sin conexión WiFi"
    return jsonify({
        "ssid":             ssid,
        "ip":               ip,
        "status":           status,
        "saved_ssid":       creds.get("ssid", "")     if creds else "",
        "saved_password":   creds.get("password", "") if creds else "",
    })


@app.route("/api/scan")
def api_scan():
    networks = scan_networks()
    return jsonify({"networks": networks})


@app.route("/api/ping")
def api_ping():
    portal_state["connected"] = True
    portal_state["last_seen"] = time.time()
    return jsonify({"ok": True})


@app.route("/api/connect", methods=["POST"])
def api_connect():
    data     = request.get_json() or {}
    ssid     = data.get("ssid", "").strip()
    password = data.get("password", "")

    if not ssid:
        return jsonify({"ok": False, "error": "SSID requerido"})

    print(f"[Portal] Guardando credenciales y programando conexión a '{ssid}'...")
    # Guardar credenciales inmediatamente
    save_credentials(ssid, password)
    portal_state["done"]       = True
    portal_state["saved_ssid"] = ssid

    # Conectar en segundo plano — 5s de espera para que el cliente reciba la respuesta
    def _connect_bg():
        time.sleep(5)
        ok, ip = connect_to_wifi(ssid, password)
        portal_state["saved_ip"] = ip or ""
        print(f"[Portal] {'✓ Conectado' if ok else '✗ Error'} a '{ssid}' — IP: {ip}")
        time.sleep(2)
        shutdown_portal()

    threading.Thread(target=_connect_bg, daemon=True).start()

    return jsonify({"ok": True, "ip": "conectando..."})


# ─── Shutdown ────────────────────────────────────────────────────────────────

_flask_server = None

def shutdown_portal():
    print("[Portal] Cerrando portal...")
    stop_dns_redirect()
    stop_hotspot()
    if _flask_server:
        _flask_server.shutdown()
    os.kill(os.getpid(), signal.SIGTERM)


# ─── Hilo de timeout ─────────────────────────────────────────────────────────

def timeout_watcher():
    """
    Fase 1 — espera TIMEOUT_SECS segundos a que alguien se conecte.
             Si nadie lo hace → cierra y continúa normal.
    Fase 2 — alguien se conectó → espera indefinidamente hasta que
             presione Guardar (portal_state["done"] = True).
    """
    print(f"[Portal] Esperando conexión por {TIMEOUT_SECS}s...")

    # Fase 1: esperar primera conexión
    deadline = time.time() + TIMEOUT_SECS
    while time.time() < deadline:
        if portal_state["done"]:
            return
        if portal_state["connected"]:
            break  # alguien entró → pasar a fase 2
        time.sleep(1)
    else:
        # Nadie se conectó en el tiempo límite
        print("[Portal] Nadie se conectó — cerrando portal y continuando normal")
        portal_state["timeout"] = True
        creds = load_credentials()
        if creds:
            print(f"[Portal] Conectando a red guardada: {creds['ssid']}")
            connect_to_wifi(creds["ssid"], creds.get("password", ""))
        shutdown_portal()
        return

    # Fase 2: alguien está en el portal → esperar indefinidamente hasta Guardar
    print("[Portal] Usuario conectado — esperando que guarde configuración...")
    while True:
        if portal_state["done"]:
            return  # api_connect maneja el cierre
        time.sleep(1)


# ─── Main ────────────────────────────────────────────────────────────────────

def read_portal_pin():
    """Lee el GPIO 17. Retorna True si está en HIGH (portal activo)."""
    try:
        import lgpio
        h = lgpio.gpiochip_open(0)
        lgpio.gpio_claim_input(h, PORTAL_GPIO_PIN, lgpio.SET_PULL_DOWN)
        time.sleep(0.1)  # estabilizar lectura
        val = lgpio.gpio_read(h, PORTAL_GPIO_PIN)
        lgpio.gpiochip_close(h)
        print(f"[Portal] GPIO {PORTAL_GPIO_PIN} = {val} ({'ALTO — activando portal' if val else 'BAJO — saltando portal'})")
        return val == 1
    except Exception as e:
        print(f"[Portal] No se pudo leer GPIO {PORTAL_GPIO_PIN}: {e} — saltando portal")
        return False


def main():
    global _flask_server

    print("=" * 50)
    print("  FracttalVision — Portal Cautivo WiFi")
    print("=" * 50)

    # Verificar root
    if os.geteuid() != 0:
        print("[Portal] ERROR: debe ejecutarse como root (sudo)")
        sys.exit(1)

    # ── Leer pin GPIO — solo activa si está en HIGH ──────────────────────────
    if not read_portal_pin():
        print("[Portal] Pin GPIO bajo — portal desactivado, iniciando modo normal")
        creds = load_credentials()
        if creds:
            ssid, ip = get_current_wifi()
            if not ip:
                print(f"[Portal] Conectando a red guardada: {creds['ssid']}")
                connect_to_wifi(creds["ssid"], creds.get("password", ""))
        sys.exit(0)

    print(f"[Portal] Pin GPIO {PORTAL_GPIO_PIN} activo — iniciando portal cautivo")

    # Verificar si ya hay red WiFi configurada y funcional
    creds = load_credentials()
    ssid, ip = get_current_wifi()

    if ssid and ssid != SSID_PORTAL and ip:
        print(f"[Portal] Ya conectado a '{ssid}' ({ip}) — saltando portal")
        sys.exit(0)

    # Levantar hotspot
    if not start_hotspot():
        print("[Portal] No se pudo crear hotspot — intentando red guardada")
        if creds:
            connect_to_wifi(creds["ssid"], creds.get("password", ""))
        sys.exit(1)

    # DNS redirect (captive portal detection)
    setup_dns_redirect()

    # Iniciar watcher de timeout en hilo separado
    t = threading.Thread(target=timeout_watcher, daemon=True)
    t.start()

    # Iniciar Flask
    print(f"[Portal] Servidor web en http://{PORTAL_IP}:{PORTAL_PORT}")
    print(f"[Portal] Conéctate al WiFi '{SSID_PORTAL}' (clave: {PORTAL_PASSWORD})")

    import werkzeug.serving
    _flask_server = werkzeug.serving.make_server("0.0.0.0", PORTAL_PORT, app)
    _flask_server.socket.settimeout(1)
    _flask_server.serve_forever(poll_interval=0.5)


if __name__ == "__main__":
    main()
