"""Phone recorder: records camera + motion sensors in the iPhone browser and sends them to this laptop.

    python capture.py          (keep `streamlit run app.py` running in another terminal)

iPhone browsers allow camera and motion access only over HTTPS, so this makes its own certificate.
"""
import datetime
import ipaddress
import json
import re
import secrets
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from vimap import data  # noqa: E402

DATA = ROOT / "data"
PORT = 8443
KEY = secrets.token_hex(3)  # stops other people on the network from uploading

PAGE = r"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SLAM Recorder</title><style>
body{font-family:system-ui;margin:0;padding:12px;background:#111;color:#eee;text-align:center}
video{width:100%;max-height:55vh;background:#000}
input,select,button{font-size:18px;padding:10px;margin:4px;border-radius:8px;border:0}
button{background:#2563eb;color:#fff;min-width:40%}button:disabled{opacity:.35}
#stop{background:#dc2626}#msg{font-size:17px;white-space:pre-wrap}</style></head><body>
<video id="v" playsinline muted autoplay></video>
<div id="info">Press Enable first. Hold the phone sideways (landscape).</div>
<div><select id="kind"><option value="run">Recording (run)</option><option value="calib">Calibration board</option></select>
<input id="name" value="test1" size="12" placeholder="run name">
<input id="square" type="number" step="0.1" value="36" size="5" style="display:none"></div>
<div><button id="enable">1. Enable</button><button id="start" disabled>2. Start</button><button id="stop" disabled>3. Stop</button></div>
<button id="retry" style="display:none">Send again</button>
<div id="msg"></div>
<script>
const $=id=>document.getElementById(id), key=new URLSearchParams(location.search).get('key');
let stream,rec,chunks=[],imu=[],on=false,t0=0,timer,count=0,lock,last;
const say=t=>$('msg').textContent=t;
$('kind').onchange=()=>{const c=$('kind').value==='calib';$('square').style.display=c?'':'none';$('name').style.display=c?'none':'';
 say(c?'Type the measured side of ONE board square in mm, then record about 40 s.':'')};
function motion(e){count++;const a=e.accelerationIncludingGravity,r=e.rotationRate;
 if(on&&a&&r&&a.x!==null&&r.alpha!==null)imu.push([(performance.now()-t0)/1000,r.alpha,r.beta,r.gamma,a.x,a.y,a.z]);}
$('enable').onclick=async()=>{try{
 if(window.DeviceMotionEvent&&DeviceMotionEvent.requestPermission){
  if(await DeviceMotionEvent.requestPermission()!=='granted')throw new Error('Motion permission denied');}
 stream=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:'environment',width:{ideal:1920},height:{ideal:1080},frameRate:{ideal:30}}});
 $('v').srcObject=stream;window.addEventListener('devicemotion',motion);
 setTimeout(()=>{if(!count){say('No motion sensor data. Allow Motion access and reload.');return;}$('start').disabled=false;say('Ready.')},1200);
 $('enable').disabled=true;}catch(e){say('Error: '+e.message)}};
$('v').onresize=()=>$('info').textContent=$('v').videoWidth+' x '+$('v').videoHeight;
$('start').onclick=async()=>{
 if($('v').videoWidth<$('v').videoHeight){say('Turn the phone sideways (turn off rotation lock), then press Start.');return;}
 const type=['video/mp4','video/webm'].find(t=>MediaRecorder.isTypeSupported(t));
 chunks=[];imu=[];rec=new MediaRecorder(stream,{mimeType:type,videoBitsPerSecond:8000000});
 rec.ondataavailable=e=>e.data.size&&chunks.push(e.data);
 rec.onstart=()=>{t0=performance.now();on=true;let s=0;timer=setInterval(()=>say('RECORDING '+(++s)+' s   sensor samples: '+imu.length),1000)};
 rec.onstop=()=>{on=false;clearInterval(timer);last={blob:new Blob(chunks,{type}),ext:type.includes('mp4')?'mp4':'webm',imu};send()};
 try{lock=await navigator.wakeLock.request('screen')}catch(e){}
 rec.start();$('start').disabled=true;$('stop').disabled=false;};
$('stop').onclick=()=>{$('stop').disabled=true;rec.stop();if(lock)lock.release()};
async function send(){
 $('retry').style.display='none';say('Sending to laptop... keep this page open.');
 try{
  const q=new URLSearchParams({key,kind:$('kind').value,name:$('name').value,square:$('square').value,ext:last.ext});
  let r=await fetch('/video?'+q,{method:'POST',body:last.blob});let j=await r.json();if(!r.ok)throw new Error(j.error);
  q.set('id',j.id);r=await fetch('/imu?'+q,{method:'POST',body:JSON.stringify({imu:last.imu,ios:/iPhone|iPad/.test(navigator.userAgent)})});
  j=await r.json();if(!r.ok)throw new Error(j.error);say(j.message);
 }catch(e){say('Failed: '+e.message);$('retry').style.display=''}
 $('start').disabled=false;}
$('retry').onclick=send;
</script></body></html>"""


def gyro_axes(t, rate, acc):
    """Browsers disagree on which of alpha/beta/gamma is x/y/z, so test both against gravity.

    A fixed world vector seen from a rotating phone obeys d(up)/dt = -w x up.
    """
    fs = 1 / np.median(np.diff(t))
    n = max(int(0.15 * fs), 1)
    smooth = lambda x: np.column_stack([np.convolve(x[:, i], np.ones(n) / n, "same") for i in range(3)])
    up = smooth(acc / np.linalg.norm(acc, axis=1, keepdims=True))
    dup = np.gradient(up, t, axis=0)
    scores = []
    for order in ([0, 1, 2], [1, 2, 0]):  # (x,y,z) = (alpha,beta,gamma)  or  (beta,gamma,alpha)
        pred = -np.cross(smooth(rate[:, order]), up)
        scores.append(float(np.sum(pred * dup) / (np.linalg.norm(pred) * np.linalg.norm(dup) + 1e-12)))
    return ([0, 1, 2], [1, 2, 0])[int(np.argmax(scores))], scores


def save_run(video, rows, ios, name):
    a = np.array(rows, float)
    if len(a) < 200:
        raise ValueError("too few sensor samples - record for at least 10 seconds")
    a = a[np.concatenate([[True], np.diff(a[:, 0]) > 1e-4])]
    t, rate, acc = a[:, 0], np.radians(a[:, 1:4]), a[:, 4:7]
    if ios:
        acc = -acc  # Safari on iOS uses the opposite sign (the pipeline also double-checks this)
    order, scores = gyro_axes(t, rate, acc)
    gyro = rate[:, order]
    name = re.sub(r"[^A-Za-z0-9_-]", "_", name).strip("_") or "run"
    base, n = name, 2
    while (DATA / "runs" / name).exists():
        name, n = f"{base}_{n}", n + 1
    with tempfile.TemporaryDirectory() as tmp:
        ns = 1_700_000_000_000_000_000 + (t * 1e9).astype(np.int64)
        for fname, v in (("Gyroscope.csv", gyro), ("TotalAcceleration.csv", acc)):
            pd.DataFrame({"time": ns, "x": v[:, 0], "y": v[:, 1], "z": v[:, 2]}).to_csv(Path(tmp) / fname, index=False)
        run = data.import_run(tmp, video, name, DATA / "runs")
    meta = data.load_meta(run)
    meta.update(source="browser recorder", gyro_axis_order=order, gyro_axis_scores=[round(s, 3) for s in scores])
    data.save_meta(run, meta)
    warn = "" if max(scores) > 0.2 else "\nWARNING: sensor check weak - wiggle/tilt the phone more."
    return (f"Saved as '{name}'. {len(t)} sensor samples, {t[-1] - t[0]:.0f} s, "
            f"{(len(t) - 1) / (t[-1] - t[0]):.0f} Hz.\nPress R on the laptop app and select it.{warn}")


UPLOADS = {}


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, kind="application/json"):
        b = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.reply(200, PAGE, "text/html") if urlparse(self.path).path == "/" else self.reply(404, {})

    def do_POST(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        size = int(self.headers.get("Content-Length", 0))
        if q.get("key") != KEY or not 0 < size < 2_000_000_000:
            self.close_connection = True
            return self.reply(403, {"error": "open the full URL printed on the laptop (with ?key=)"})
        try:
            if url.path == "/video":
                ident = secrets.token_hex(4)
                path = Path(tempfile.gettempdir()) / f"vislam_{ident}.{'webm' if q.get('ext') == 'webm' else 'mp4'}"
                with open(path, "wb") as f:
                    left = size
                    while left:
                        chunk = self.rfile.read(min(left, 1 << 20))
                        if not chunk:
                            raise ValueError("upload interrupted")
                        f.write(chunk)
                        left -= len(chunk)
                UPLOADS[ident] = path
                return self.reply(200, {"id": ident})
            if url.path == "/imu":
                body = json.loads(self.rfile.read(size))
                video = UPLOADS[q["id"]]
                if q.get("kind") == "calib":
                    DATA.mkdir(exist_ok=True)
                    r = subprocess.run([sys.executable, str(ROOT / "tools" / "calibrate.py"), str(video), "--square-mm",
                                        str(float(q["square"])), "--out", str(DATA / "camera.json")],
                                       capture_output=True, text=True)
                    if r.returncode:
                        raise ValueError((r.stderr or r.stdout).strip()[-400:])
                    shutil.copy(video, DATA / ("calibration_video" + video.suffix))
                    msg = "Calibration done: " + r.stdout.strip()
                else:
                    msg = save_run(video, body["imu"], body.get("ios"), q.get("name", "run"))
                video.unlink(missing_ok=True)
                UPLOADS.pop(q["id"], None)
                print(msg)
                return self.reply(200, {"message": msg})
            self.reply(404, {"error": "unknown"})
        except Exception as e:  # noqa: BLE001
            print("error:", e)
            self.reply(400, {"error": str(e)})


def local_ips():
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        ips.update(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass
    return sorted(i for i in ips if not i.startswith("127.")) or ["127.0.0.1"]


def make_certificate(ips):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "vislam-recorder")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=30))
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(i)) for i in ips]), False)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), False)
            .sign(key, hashes.SHA256()))
    folder = Path(tempfile.mkdtemp())
    (folder / "cert.pem").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    (folder / "key.pem").write_bytes(key.private_bytes(serialization.Encoding.PEM,
                                                        serialization.PrivateFormat.TraditionalOpenSSL,
                                                        serialization.NoEncryption()))
    return folder / "cert.pem", folder / "key.pem"


def main():
    ips = local_ips()
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(*make_certificate(ips))
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    print("Open ONE of these on the iPhone (same hotspot):")
    for ip in ips:
        print(f"   https://{ip}:{PORT}/?key={KEY}")
    print("Safari will warn about the certificate: Show Details > visit this website.   Ctrl+C to stop.")
    server.serve_forever()


if __name__ == "__main__":
    main()
