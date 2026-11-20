"""A small zoom/pan viewer for one cached catalogue diagram (plain HTML + JS, no extra framework).

It shows the ORIGINAL picture only. It never draws markers or highlights, because callout positions are
not verified (see app/diagrams.py)."""
from __future__ import annotations

import base64
from html import escape
from pathlib import Path

_TEMPLATE = """<!doctype html><meta charset="utf-8">
<style>
 html,body{margin:0;height:100%;font-family:system-ui,sans-serif}
 #bar{display:flex;gap:6px;align-items:center;padding:4px 2px;font-size:13px;color:#444}
 #bar button{font-size:16px;min-width:34px;height:30px;border:1px solid #bbb;border-radius:6px;background:#f6f6f6;cursor:pointer}
 #stage{position:relative;height:calc(100% - 46px);overflow:hidden;border:1px solid #ccc;border-radius:6px;
        background:#fff;touch-action:none;cursor:grab}
 #img{position:absolute;left:0;top:0;transform-origin:0 0;user-select:none;-webkit-user-drag:none;max-width:none}
</style>
<div id="bar"><button id="in" title="Zoom in">+</button><button id="out" title="Zoom out">&minus;</button>
<button id="fit" title="Fit to window">Fit</button><span>__CAPTION__</span></div>
<div id="stage"><img id="img" alt="__ALT__" src="data:image/png;base64,__DATA__"></div>
<script>
const stage=document.getElementById('stage'),img=document.getElementById('img');
let s=1,x=0,y=0,fitScale=1;const pts=new Map();let lastDist=0;
function apply(){img.style.transform=`translate(${x}px,${y}px) scale(${s})`;}
function fit(){const w=stage.clientWidth,h=stage.clientHeight,iw=img.naturalWidth||1,ih=img.naturalHeight||1;
 fitScale=Math.min(w/iw,h/ih);s=fitScale;x=(w-iw*s)/2;y=(h-ih*s)/2;apply();}
function zoomAt(f,cx,cy){const n=Math.min(Math.max(s*f,fitScale*0.9),fitScale*10);f=n/s;
 x=cx-(cx-x)*f;y=cy-(cy-y)*f;s=n;apply();}
img.onload=fit;window.onresize=fit;if(img.complete)fit();
stage.addEventListener('wheel',e=>{e.preventDefault();const r=stage.getBoundingClientRect();
 zoomAt(e.deltaY<0?1.2:1/1.2,e.clientX-r.left,e.clientY-r.top);},{passive:false});
stage.addEventListener('pointerdown',e=>{stage.setPointerCapture(e.pointerId);pts.set(e.pointerId,[e.clientX,e.clientY]);});
stage.addEventListener('pointermove',e=>{if(!pts.has(e.pointerId))return;const p=pts.get(e.pointerId);
 if(pts.size===1){x+=e.clientX-p[0];y+=e.clientY-p[1];apply();}
 pts.set(e.pointerId,[e.clientX,e.clientY]);
 if(pts.size===2){const [a,b]=[...pts.values()];const d=Math.hypot(a[0]-b[0],a[1]-b[1]);
  if(lastDist){const r=stage.getBoundingClientRect();zoomAt(d/lastDist,(a[0]+b[0])/2-r.left,(a[1]+b[1])/2-r.top);}lastDist=d;}});
const up=e=>{pts.delete(e.pointerId);lastDist=0;};
stage.addEventListener('pointerup',up);stage.addEventListener('pointercancel',up);
const c=()=>[stage.clientWidth/2,stage.clientHeight/2];
document.getElementById('in').onclick=()=>zoomAt(1.4,...c());
document.getElementById('out').onclick=()=>zoomAt(1/1.4,...c());
document.getElementById('fit').onclick=fit;
</script>"""


def viewer_html(image_path: Path, caption: str, alt: str) -> str:
    data = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
    return (_TEMPLATE.replace("__DATA__", data).replace("__CAPTION__", escape(caption))
            .replace("__ALT__", escape(alt, quote=True)))
