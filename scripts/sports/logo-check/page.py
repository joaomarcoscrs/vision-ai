from paths import OUT, ASSETS
import base64
from graphics import scene
from geometry import INSIDE
from io import BytesIO


def b64(b):
    return base64.b64encode(b).decode()


page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Court Vision • Austin Reaves</title>
<style>
@font-face{font-family:Anton;src:url(data:font/ttf;base64,FONTDATA)}
*{box-sizing:border-box}body{background:#080b11;color:#fff;margin:auto;padding:24px 22px;max-width:1130px;font:16px Arial,sans-serif}
header,footer,nav,section{display:flex;align-items:center;justify-content:space-between;gap:16px}
header{border-bottom:1px solid #344050;padding-bottom:18px}
small,footer,summary,button{font:13px Menlo,monospace;color:#bbc8d5}
b{color:#ffca3a;font:28px Anton,sans-serif}h1{font:40px Anton,sans-serif;margin:0}
main{display:grid;grid-template-columns:1fr 1fr;gap:22px;align-items:center;margin:18px 0}
article{background:#101923;border-radius:8px;overflow:hidden}
article section{padding:13px 18px}article small{color:#69e6f9}img,video{width:100%;display:block;border-radius:5px}video{aspect-ratio:4/5}
nav{justify-content:center;margin-bottom:18px}
button{font-weight:bold;background:#202933;cursor:pointer;padding:12px 18px;color:white;border:none;border-radius:5px}button:hover{background:#3a485a}#start{background:#ffca3a;color:#080b11}#call{color:#45ffa2}footer{border-top:1px solid #344050;padding:18px 0}a{color:inherit}
summary{cursor:pointer}p{max-width:74ch;line-height:1.6;color:#ced6df}
@media(max-width:720px){main{grid-template-columns:1fr;gap:8px}article img{object-fit:contain;height:32vh}body{padding:12px}h1{font-size:29px}button{font-size:11px;padding:12px 9px}nav{gap:7px}footer,small{font-size:11px}header{padding-bottom:10px}b{font-size:19px}}
</style><body>
<header><b>COURT VISION</b><small>SHOT REVIEW &nbsp; / &nbsp; LAL 15</small></header>
<main><article><section><h1>AUSTIN REAVES</h1><small>SAM 3D BODY</small></section><img src="data:image/png;base64,STILLDATA" alt="Single static reconstruction of the pose at the shot with the right foot circled"></article>
<video muted playsinline controls preload="auto" aria-label="Floor projection review" src="data:video/mp4;base64,MP4DATA"></video></main>
<nav><button id="start">▶ Play review</button><button id="top">Overhead</button><button id="call">✓ The call</button></nav>
<footer><small>Estimated projection · Single camera</small><a href="https://x.com/NBA/status/2137578785071681787" target="_blank" rel="noreferrer">Source @NBA ↗</a></footer>
<details><summary>How to read the call</summary><p>“Inside” means that part of the right foot projects onto the purple S. The green region marks the intersection. The wood is illustrative. The lettering comes from aligned stills of the play.</p><p>SAM 3D Body estimates the pose. I fit a plane through the lowest point of each foot, assuming a level camera roll and both feet at the same height. The cyan outlines come from projecting the lower part of the estimated feet. This is a footprint estimate, not evidence of physical contact or a measurement of the shoe soles.</p></details>
<script>
const video=document.querySelector('video')
function seek(t){video.pause();video.currentTime=t}
document.querySelector('#start').onclick=()=>{video.currentTime=0;video.play()}
document.querySelector('#top').onclick=()=>seek(5.05)
document.querySelector('#call').onclick=()=>seek(9.3)
video.onplay=()=>{document.querySelector('#start').textContent='↻ Restart'}
video.onpause=()=>{document.querySelector('#start').textContent='▶ Play review'}
</script></body></html>"""


def build():
    buf = BytesIO()
    scene(815, 930).save(buf, "PNG")
    html = (
        page.replace("FONTDATA", b64((ASSETS / "Anton-Regular.ttf").read_bytes()))
        .replace("STILLDATA", b64(buf.getvalue()))
        .replace("MP4DATA", b64((OUT / "var-floor.mp4").read_bytes()))
    )
    if not INSIDE:
        html = html.replace("✓ The call", "The call")
    (OUT / "var-review.html").write_text(html, encoding="utf-8")
