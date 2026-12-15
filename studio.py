"""Local Food-101 upload app. Run with .venv/bin/python studio.py."""
import hashlib
import io
import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from PIL import Image, ImageOps

from models import DEIT, RESNET, build_classifier, image_transform

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
torch.set_num_threads(min(4, torch.get_num_threads()))
classes = json.loads(Path('splits/classes.json').read_text())
names = [c['class_name'].replace('_', ' ').capitalize() for c in classes]
credits = json.loads(Path('external-photos/credits.json').read_text())
gallery = {f"/photos/{entry['file']}": entry for entry in credits.values()}
models = []
for key in (DEIT, RESNET):
    model = build_classifier(key, len(classes))
    saved = torch.load(f'local-data/checkpoints/{key}.pt', map_location='cpu', weights_only=True)
    if saved['classes'] != classes or saved['model'] != key:
        raise ValueError(f'Checkpoint mismatch for {key}')
    model.head.load_state_dict(saved['head_state_dict'])
    models.append(model.eval())
transform = image_transform()
lock = threading.Lock()


@torch.inference_mode()
def classify(data):
    with Image.open(io.BytesIO(data), formats=['JPEG','PNG','WEBP']) as photo:
        if photo.width * photo.height > 40000000:
            raise ValueError('Photo too large')
        # Use the same crop and normalization as in training.
        batch = transform(ImageOps.exif_transpose(photo).convert('RGB')).unsqueeze(0)
    results = []
    for model in models:
        scores, ids = model(batch).softmax(1)[0].topk(3)
        results.append([[names[i], v] for i,v in zip(ids.tolist(), scores.tolist())])
    # Match the photo to its credit after both models have made their predictions.
    digest = hashlib.sha256(data).hexdigest()
    return dict(results=results, source=credits.get(digest), digest=digest)


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, mime='application/json', status=200):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/':
            self.reply(Path('studio.html').read_bytes(), 'text/html; charset=utf-8')
        elif self.path == '/labels':
            self.reply(json.dumps(names).encode())
        elif self.path == '/gallery':
            self.reply(json.dumps(list(gallery.values())).encode())
        elif self.path in gallery:
            path = Path('external-photos') / gallery[self.path]['file']
            self.reply(path.read_bytes(), 'image/jpeg')
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != '/predict' or self.headers.get('Origin') != origin:
            return self.send_error(403)
        try:
            size = int(self.headers.get('Content-Length', 0))
            if not 0 < size <= 20*1024**2:
                return self.send_error(413)
            with lock:
                result = classify(self.rfile.read(size))
        except (ValueError, OSError, Image.DecompressionBombError):
            return self.send_error(400)
        self.reply(json.dumps(result).encode())


if __name__ == '__main__':
    server = ThreadingHTTPServer(('127.0.0.1', 8765), Handler)
    origin = 'http://127.0.0.1:8765'
    print(origin, flush=True)
    if not os.getenv('STUDIO_NO_OPEN'):
        webbrowser.open(origin)
    server.serve_forever()
