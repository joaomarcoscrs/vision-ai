"""The two public files this demo needs. They are downloaded, checked and never committed."""

import hashlib
import urllib.request
from pathlib import Path

LOCAL = Path(__file__).parent / "local"
BASE = "https://apollojournals.org/alsj/a16/"
FILES = {
    "photo": ("AS16-113-18339HR.jpg", "1919a4ed3dd49c11e61a37d1aebbb891bc9424661fef0fc80b1e52a62f9ff384"),
    "clip": ("a16v.1202523.mpg", "fd632ec95383159af1dbeaa9a64bf4efe745434eacd274e938faeb103a555ba0"),
}
PHOTO, CLIP = (LOCAL / FILES[k][0] for k in ("photo", "clip"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch():
    LOCAL.mkdir(exist_ok=True)
    for name, expected in FILES.values():
        path = LOCAL / name
        if path.exists() and digest(path) == expected:
            continue
        print("Downloading", BASE + name)
        request = urllib.request.Request(BASE + name, headers={"User-Agent": "moon-jump-demo"})
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise SystemExit(f"{name} changed since this demo was written. Check it before using it.")
        path.write_bytes(data)
