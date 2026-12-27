"""Neon live beam-tracking view on a plain canvas. Author: Deepak"""
import json


def scene_html(data):
    return _HTML.replace("__D__", json.dumps(data, separators=(",", ":")))


_HTML = """<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1"><style>
body{margin:0;background:#07060f;color:#e8e6ff;font:12px 'JetBrains Mono',ui-monospace,monospace}
canvas{width:100%;height:520px;display:block;border-radius:18px;border:1px solid #2b2752;box-sizing:border-box}
#k{display:flex;gap:6px;flex-wrap:wrap;padding:8px 0}button{font:inherit;color:#e8e6ff;background:#15122b;border:1px solid #3a3470;border-radius:20px;padding:5px 13px;cursor:pointer}
button.on{background:linear-gradient(90deg,#00e5ff,#b14cff);color:#07060f;border-color:transparent}</style>
<canvas id="c"></canvas><div id="k"><button id="p" class="on">Play</button><button data-s="1">Slow</button><button data-s="3" class="on">Normal</button><button data-s="8">Fast</button></div>
<script>
const D=__D__,c=document.getElementById('c'),g=c.getContext('2d');
let W,H=520,t=0,speed=3,play=!matchMedia('(prefers-reduced-motion: reduce)').matches,last=0,score=[0,0,0];
const AI='#00e5ff',GP='#ff3ea5',TR='#c6ff3d';
function size(){W=c.getBoundingClientRect().width;const d=devicePixelRatio||1;c.width=W*d;c.height=H*d;g.setTransform(d,0,0,d,0,0)}
const top_=58,bot=130;
function P(x,y,z){const v=Math.max(0,Math.min(1,(y+4)/68)),k=1-0.34*v;return[W/2+x*(W/172)*k,H-bot-v*(H-bot-top_)-(z||0)*2.1*k]}
function poly(p,f,s){g.beginPath();p.forEach((q,i)=>i?g.lineTo(...q):g.moveTo(...q));g.closePath();if(f){g.fillStyle=f;g.fill()}if(s){g.strokeStyle=s;g.lineWidth=1;g.stroke()}}
function beam(s,col,wid,len,dash){const a=Math.asin(Math.max(-.999,Math.min(.999,s))),o=P(0,0,8),pts=[o];
 for(let i=-1;i<=1;i++){const q=a+i*wid;let r=len;if(Math.cos(q)*r>62)r=62/Math.max(Math.cos(q),.05);if(Math.abs(Math.sin(q)*r)>80)r=80/Math.abs(Math.sin(q));pts.push(P(Math.sin(q)*r,Math.cos(q)*r,1.5))}
 const gr=g.createLinearGradient(o[0],o[1],pts[2][0],pts[2][1]);gr.addColorStop(0,col+'cc');gr.addColorStop(1,col+'10');g.setLineDash(dash?[6,5]:[]);poly(pts,dash?null:gr,col);g.setLineDash([])}
function draw(){
 const i=Math.floor(t)%D.f.length,j=(i+1)%D.f.length,a=D.f[i],same=a.run===D.f[j].run,q=same?t%1:0,b=D.f[j];
 const L=(u,v)=>u+(v-u)*q,x=L(a.u[0],b.u[0]),y=L(a.u[1],b.u[1]);
 g.fillStyle='#07060f';g.fillRect(0,0,W,H);
 g.strokeStyle='#1d1a3d';g.lineWidth=1;for(let gx=-80;gx<=80;gx+=10){g.beginPath();g.moveTo(...P(gx,-4));g.lineTo(...P(gx,64));g.stroke()}
 for(let gy=0;gy<=60;gy+=10){g.beginPath();g.moveTo(...P(-82,gy));g.lineTo(...P(82,gy));g.stroke()}
 beam(a.ai,AI,.035,85);beam(a.geo,GP,.018,80);beam(a.best,TR,.022,88,true);
 [...D.b].sort((m,n)=>n[1]-m[1]).forEach(([x0,y0,x1,y1],n)=>{const h=9+(n*5)%9,B=[P(x0,y0),P(x1,y0),P(x1,y1),P(x0,y1)],T=[P(x0,y0,h),P(x1,y0,h),P(x1,y1,h),P(x0,y1,h)];
  poly([B[0],B[1],T[1],T[0]],'#161236','#5b4fd1');poly([B[1],B[2],T[2],T[1]],'#100d28','#3d3494');poly([B[3],B[0],T[0],T[3]],'#100d28','#3d3494');poly(T,'#1f1a4a','#8a7bff')});
 a.v.forEach((v,n)=>{const w=same?b.v[n]:v,dx=Math.abs(w[0]-v[0])<20?(w[0]-v[0])*q:0,h=v[4];if(!h)return;const x0=v[0]+dx,x1=v[2]+dx;
  poly([P(x0,v[1],h),P(x1,v[1],h),P(x1,v[3],h),P(x0,v[3],h)],h>2?'#ffb02088':'#ffffff33','#ffb020')});
 const u=P(x,y,1.5),gp=P(a.g[0],a.g[1],1.5);
 g.strokeStyle=GP;g.beginPath();g.arc(...gp,5,0,7);g.stroke();
 g.shadowColor=a.blk?'#ff5a36':'#fff';g.shadowBlur=18;g.fillStyle=a.blk?'#ff5a36':'#fff';g.beginPath();g.arc(...u,6,0,7);g.fill();
 g.shadowColor=AI;g.fillStyle=AI;g.beginPath();g.arc(...P(0,0,8),5,0,7);g.fill();g.shadowBlur=0;
 const base=H-14,bw=(W-28)/64,mx=Math.max(...a.p),ai=a.ib,gi=a.ig;
 a.p.forEach((p,n)=>{const h=Math.max(2,(p-mx+35)/35*76);g.fillStyle=n===ai?AI:n===gi?GP:n===a.it?TR:'#3a3470';g.fillRect(14+n*bw,base-h,Math.max(1,bw-1.5),h)});
 g.fillStyle='#8f89c9';g.fillText('TRUE POWER ON ALL 64 BEAMS',14,H-100);
 g.fillStyle=AI;g.fillText('■ AI  -'+a.la.toFixed(1)+' dB',12,20);g.fillStyle=GP;g.fillText('■ GPS  -'+a.lg.toFixed(1)+' dB',12,36);
 g.fillStyle=TR;g.fillText('┄ best beam',12,52);
 if(a.blk){g.fillStyle='#ff5a36';g.textAlign='right';g.fillText('⚠ LINE OF SIGHT BLOCKED',W-12,20);g.textAlign='left'}
 const n=D.f.length;g.textAlign='right';g.fillStyle='#e8e6ff';g.fillText('within 3 dB, whole tour: AI '+D.s[0]+'% · GPS '+D.s[1]+'%',W-12,H-100);g.textAlign='left';
}
function loop(now){const dt=Math.min(.1,(now-last)/1000);last=now;if(play)t=(t+dt*speed)%D.f.length;draw();requestAnimationFrame(loop)}
const pb=document.getElementById('p');pb.classList.toggle('on',play);pb.onclick=()=>{play=!play;pb.classList.toggle('on',play)};
document.querySelectorAll('[data-s]').forEach(e=>e.onclick=()=>{speed=+e.dataset.s;document.querySelectorAll('[data-s]').forEach(o=>o.classList.toggle('on',o===e))});
addEventListener('resize',size);size();requestAnimationFrame(loop);
</script>"""
