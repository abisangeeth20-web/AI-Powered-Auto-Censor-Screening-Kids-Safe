"""Custom HTML5 video component for the Kids-Safe player.

Reads the JSON manifest and, while Kids-Safe is ON, checks the playhead on every
animation frame (~60x per second, so single words are muted on time):
    mute -> video.muted = true for [start, end]
    blur -> CSS blur filter on the video for [start, end]
    skip -> jump to end
Nothing is re-encoded - the original file is streamed as-is.
Profiles: Kids (all actions) / Teens (only strong abuse, nudity, gore, violence).
"""
from __future__ import annotations

import json

TEMPLATE = r"""
<div id="wrap" style="font-family:system-ui,Segoe UI,sans-serif;color:#eee;background:linear-gradient(180deg,#14141f,#0b0b12);padding:14px;border-radius:18px;border:1px solid #26263c">
  <div style="display:flex;gap:12px;align-items:center;margin-bottom:8px;flex-wrap:wrap">
    <label style="display:flex;align-items:center;gap:8px;cursor:pointer;font-weight:600">
      <span>Kids-Safe</span>
      <span id="sw" style="width:48px;height:26px;border-radius:13px;background:#7c5cff;position:relative;display:inline-block;transition:.2s">
        <span id="knob" style="position:absolute;top:3px;left:25px;width:20px;height:20px;border-radius:50%;background:white;transition:.2s"></span>
      </span>
      <span id="swtxt">ON</span>
    </label>
    <select id="profile" style="background:#222;color:#eee;border:1px solid #444;border-radius:6px;padding:3px 6px">
      <option value="kids" __KSEL__>Kids profile (U) - filter everything</option>
      <option value="teens" __TSEL__>Teens profile (UA) - only strong content</option>
    </select>
    <span id="badge" style="margin-left:auto;padding:3px 10px;border-radius:10px;background:#333;font-size:13px">ready</span>
  </div>
  <div style="position:relative">
    <video id="v" src="__SRC__" poster="__POSTER__" controls preload="metadata" style="width:100%;max-height:__H__px;background:black;border-radius:12px;transition:filter .15s;box-shadow:0 20px 60px rgba(0,0,0,.6)"></video>
    <div id="overlay" style="display:none;position:absolute;top:10px;left:10px;background:rgba(0,0,0,.65);padding:4px 10px;border-radius:8px;font-size:13px"></div>
  </div>
  <div id="bar" style="position:relative;height:14px;background:#2a2a2a;border-radius:7px;margin-top:8px;overflow:hidden;cursor:pointer"></div>
  <div style="display:flex;gap:14px;font-size:12px;margin-top:6px;color:#aaa">
    <span><b style="color:#e6b800">&#9632;</b> mute</span><span><b style="color:#ff7f0e">&#9632;</b> blur</span>
    <span><b style="color:#d62728">&#9632;</b> skip</span><span id="stats"></span>
  </div>
  <div id="log" style="font-size:12px;color:#9ad;margin-top:6px;height:54px;overflow:auto"></div>
</div>
<script>
const M = __MANIFEST__;
const v = document.getElementById('v'), badge = document.getElementById('badge'), ov = document.getElementById('overlay');
const TEEN = new Set(['strong_abuse','nudity','gore','violence']);
let on = __ON__, profile = '__PROFILE__', userMuted = false, applied = {mute:false, blur:false};
const COLORS = {mute:'#e6b800', blur:'#ff7f0e', skip:'#d62728'};
function active(a){ return profile === 'kids' || a.categories.some(c => TEEN.has(c)); }
function drawBar(){
  const bar = document.getElementById('bar'); bar.innerHTML = '';
  const D = v.duration || M.duration || 1; let n = 0;
  M.actions.forEach(a => { if(!active(a)) return; n++;
    const d = document.createElement('div');
    d.style.cssText = `position:absolute;top:0;height:100%;left:${a.start/D*100}%;width:${Math.max(.4,(a.end-a.start)/D*100)}%;background:${COLORS[a.action]};opacity:${on?0.95:0.35}`;
    d.title = `${a.action} ${a.start.toFixed(1)}-${a.end.toFixed(1)}s (${a.categories.join(', ')})`;
    bar.appendChild(d); });
  const ph = document.createElement('div'); ph.id='ph';
  ph.style.cssText='position:absolute;top:0;width:2px;height:100%;background:white;left:0'; bar.appendChild(ph);
  document.getElementById('stats').textContent = `${n} filtered segment(s) in this profile`;
}
function log(msg){ const l=document.getElementById('log'); l.innerHTML = `<div>${new Date().toLocaleTimeString()} - ${msg}</div>` + l.innerHTML; }
function setSwitch(){
  document.getElementById('sw').style.background = on ? '#7c5cff' : '#555';
  document.getElementById('knob').style.left = on ? '25px' : '3px';
  document.getElementById('swtxt').textContent = on ? 'ON' : 'OFF';
  if(!on){ v.style.filter=''; if(applied.mute){ v.muted = userMuted; } applied={mute:false,blur:false}; ov.style.display='none'; badge.textContent='Kids-Safe off - original movie'; badge.style.background='#444'; }
  drawBar();
}
document.getElementById('sw').parentElement.onclick = () => { on = !on; setSwitch(); log('Kids-Safe ' + (on?'ON':'OFF')); };
document.getElementById('profile').onchange = e => { profile = e.target.value; drawBar(); log('profile: ' + profile); };
document.getElementById('bar').onclick = e => { const r = e.currentTarget.getBoundingClientRect(); v.currentTime = (e.clientX - r.left)/r.width*(v.duration||1); };
v.addEventListener('loadedmetadata', drawBar);
v.addEventListener('volumechange', () => { if(!applied.mute) userMuted = v.muted; });
function tick(){
  const t = v.currentTime, D = v.duration || 1;
  const ph = document.getElementById('ph'); if(ph) ph.style.left = (t/D*100) + '%';
  if(on){
    let mute=false, blur=false, label='';
    for(const a of M.actions){
      if(!active(a)) continue;
      if(t >= a.start - 0.05 && t < a.end){
        if(a.action==='skip'){ v.currentTime = a.end + 0.01; log(`skipped ${a.start.toFixed(1)}-${a.end.toFixed(1)}s (${a.categories.join(', ')})`); return requestAnimationFrame(tick); }
        if(a.action==='mute') mute = true;
        if(a.action==='blur') blur = true;
        label = a.categories.join(', ');
      }
    }
    if(mute !== applied.mute){ if(mute){ v.muted = true; log('muted: ' + label); } else { v.muted = userMuted; } applied.mute = mute; }
    if(blur !== applied.blur){ v.style.filter = blur ? 'blur(28px) brightness(.8)' : ''; if(blur) log('blurred: ' + label); applied.blur = blur; }
    if(mute || blur){ ov.style.display='block'; ov.textContent = (mute?'\u{1F507} ':'') + (blur?'\u{1F441}‍\u{1F5E8} blurred ':'') + '(' + label + ')';
      badge.textContent='filtering'; badge.style.background='#c0262d'; }
    else { ov.style.display='none'; badge.textContent='Kids-Safe active'; badge.style.background='#1b8a3a'; }
  }
  requestAnimationFrame(tick);
}
setSwitch(); requestAnimationFrame(tick);
</script>
"""


def player_html(video_url: str, manifest: dict, max_height: int = 420, profile: str = "kids", on: bool = True,
                poster_url: str = "") -> str:
    profile = "teens" if profile == "teens" else "kids"
    return (TEMPLATE.replace("__SRC__", video_url).replace("__H__", str(max_height))
            .replace("__MANIFEST__", json.dumps(manifest)).replace("__POSTER__", poster_url).replace("__ON__", "true" if on else "false")
            .replace("__PROFILE__", profile).replace("__KSEL__", "selected" if profile == "kids" else "")
            .replace("__TSEL__", "selected" if profile == "teens" else ""))
