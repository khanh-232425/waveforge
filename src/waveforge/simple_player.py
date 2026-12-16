"""A single browser audio control for A/B listening without waveform manipulation."""

from __future__ import annotations

import base64
import json

from streamlit import runtime


def media_url(data: bytes, coordinate: str) -> str:
    """Register the same WAV bytes used by the download button with Streamlit."""
    if runtime.exists():
        return runtime.get_instance().media_file_mgr.add(data, "audio/wav", coordinate)
    return "data:audio/wav;base64," + base64.b64encode(data).decode("ascii")


def player_html(original_url: str, edited_url: str | None, name: str) -> str:
    """One audio element; the A/B switch seeks to the clamped prior timestamp."""
    tracks = json.dumps({"original": original_url, "edited": edited_url})
    safe_name = json.dumps(name).replace("<", "\\u003c")
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root {{color-scheme:light;font-family:system-ui,-apple-system,sans-serif;color:#14223D}}
* {{box-sizing:border-box}}
body {{margin:0;background:transparent}}
.card {{background:#fff;border:2px solid #DCE3F4;border-radius:24px;padding:20px 22px;box-shadow:0 10px 28px #14223D0D}}
.top {{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:13px}}
.title {{font-weight:800;font-size:16px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.switch {{display:flex;background:#F0F3FB;border-radius:999px;padding:4px;gap:3px}}
button {{font:inherit;cursor:pointer;border:0;transition:background-color 150ms,box-shadow 150ms,transform 150ms}}
button:hover {{box-shadow:0 3px 12px #14223D25}} button:active {{transform:scale(.97)}}
button:focus-visible,input:focus-visible {{outline:3px solid #3157D5;outline-offset:3px}}
.switch button {{padding:8px 15px;border-radius:999px;background:transparent;color:#334461;font-weight:700;white-space:nowrap}}
.switch button[aria-pressed="true"] {{background:#3157D5;color:white;box-shadow:0 2px 8px #3157D544}}
.switch button.edited[aria-pressed="true"] {{background:#FFD5B5;color:#14223D}}
.switch button:disabled {{opacity:.42;cursor:not-allowed;box-shadow:none}}
.controls {{display:flex;align-items:center;gap:13px}}
.play {{width:50px;height:50px;flex:0 0 50px;border-radius:16px;background:#3157D5;color:white;font-weight:900;font-size:20px}}
.progress {{flex:1;min-width:30px;accent-color:#3157D5;cursor:pointer}}
.time {{font-size:13px;color:#4F607D;min-width:83px;text-align:right;font-variant-numeric:tabular-nums}}
.note {{font-size:12px;color:#596A85;margin-top:12px}}
@media(max-width:510px) {{.top {{align-items:flex-start;flex-direction:column}}.switch {{width:100%}}.switch button {{flex:1}}}}
@media(prefers-reduced-motion:reduce) {{button {{transition:none}}}}
</style>
<div class="card">
  <div class="top"><div class="title" id="title"></div>
    <div class="switch" role="group" aria-label="Compare audio">
      <button id="original" type="button" aria-pressed="true">Original</button>
      <button id="edited" type="button" class="edited" aria-pressed="false">Edited</button>
    </div>
  </div>
  <div class="controls">
    <button id="play" type="button" class="play" aria-label="Play">▶</button>
    <input id="progress" class="progress" type="range" min="0" max="1000" value="0" aria-label="Playback progress">
    <span class="time" id="time">0:00 / 0:00</span>
  </div>
  <div class="note" id="note">Switch versions at any moment to compare the same point.</div>
  <audio id="audio" preload="metadata"></audio>
</div>
<script>
const tracks={tracks}, title={safe_name};
const audio=document.getElementById('audio');
const play=document.getElementById('play');
const progress=document.getElementById('progress');
const time=document.getElementById('time');
const original=document.getElementById('original');
const edited=document.getElementById('edited');
const note=document.getElementById('note');
document.getElementById('title').textContent=title;
edited.disabled=!tracks.edited;
if(!tracks.edited) note.textContent='Edited audio is processing or unavailable.';
let selected='original';
function clock(t) {{ if(!Number.isFinite(t)) return '0:00'; const s=Math.floor(t); return Math.floor(s/60)+':'+String(s%60).padStart(2,'0'); }}
function update() {{
  const duration=Number.isFinite(audio.duration)?audio.duration:0;
  time.textContent=clock(audio.currentTime)+' / '+clock(duration);
  progress.value=duration?Math.round(1000*audio.currentTime/duration):0;
  play.textContent=audio.paused?'▶':'❚❚';
  play.setAttribute('aria-label',audio.paused?'Play':'Pause');
}}
function select(which) {{
  if(which===selected || !tracks[which]) return;
  const position=audio.currentTime, resume=!audio.paused;
  audio.pause(); selected=which;
  original.setAttribute('aria-pressed',String(which==='original'));
  edited.setAttribute('aria-pressed',String(which==='edited'));
  audio.src=tracks[which]; audio.load();
  audio.addEventListener('loadedmetadata',function restore() {{
    audio.removeEventListener('loadedmetadata',restore);
    audio.currentTime=Math.min(position,Math.max(0,(Number.isFinite(audio.duration)?audio.duration:0)-.01));
    if(resume) audio.play().catch(()=>{{}});
    update();
  }});
}}
original.onclick=()=>select('original'); edited.onclick=()=>select('edited');
play.onclick=()=>{{ if(audio.paused) audio.play().catch(()=>{{}}); else audio.pause(); update(); }};
progress.oninput=()=>{{ if(Number.isFinite(audio.duration)) audio.currentTime=audio.duration*Number(progress.value)/1000; update(); }};
for(const event of ['loadedmetadata','timeupdate','play','pause','ended','error']) audio.addEventListener(event,update);
audio.src=tracks.original; audio.load(); update();
</script></html>"""
