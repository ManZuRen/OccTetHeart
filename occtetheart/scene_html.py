"""Self-contained interactive WebGL scene, no CDN or additional dependencies."""
import base64
import json
import numpy as np


def save_scene(path, initial, final, pred_points, gt_points, max_points=200000):
    def encode(x, dtype):
        return base64.b64encode(np.ascontiguousarray(x, dtype=dtype).tobytes()).decode("ascii")
    def geom(mesh):
        if mesh is None:
            return None
        v,f = mesh
        edges = np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0)
        return dict(v=encode(v,"<f4"),f=encode(f,"<u4"),e=encode(edges,"<u4"))
    def points(p):
        if len(p)>max_points:
            p=p[np.random.default_rng(0).choice(len(p),max_points,replace=False)]
        return encode(p,"<f4")
    combined=np.concatenate([final[0]] + ([] if initial is None else [initial[0]]) +
                            [p for p in (pred_points,gt_points) if len(p)],axis=0)
    lo,hi=combined.min(0),combined.max(0)
    data=dict(initial=geom(initial),final=geom(final),pred=points(pred_points),gt=points(gt_points),
              center=((lo+hi)/2).tolist(),radius=max(float(np.linalg.norm(hi-lo)/2),1e-6),
              predCount=len(pred_points),gtCount=len(gt_points),maxPoints=max_points)
    path.write_text(HTML.replace("__DATA__",json.dumps(data,separators=(",",":"))),encoding="utf-8")


HTML = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>OccTetHeart · 3D 拟合结果</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101820;color:#dde9f1;font:14px system-ui,sans-serif}
header{display:flex;align-items:center;gap:15px;padding:12px 18px;background:#1b2935;flex-wrap:wrap}
h1{font-size:17px;margin:0;font-weight:600}label{white-space:nowrap;cursor:pointer}
button,select{border:1px solid #526575;border-radius:5px;padding:6px 10px;background:#263746;color:#edf4fa;cursor:pointer}
input{vertical-align:middle}canvas{display:block;width:100vw;height:calc(100dvh - 108px);touch-action:none;cursor:grab}
canvas:active{cursor:grabbing}footer{padding:8px 18px;color:#b3c4d2;font-size:12px}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px}#error{color:#ff9b9b}
</style>
<header><h1>OccTetHeart — 3D</h1>
<label><input id="initial" type="checkbox"><i class="dot" style="background:#b0bbc4"></i> 初始网格</label>
<label><input id="final" type="checkbox" checked><i class="dot" style="background:#69bce9"></i> 最终网格</label>
<label><input id="pred" type="checkbox" checked><i class="dot" style="background:#24baff"></i> 预测占据</label>
<label><input id="gt" type="checkbox" checked><i class="dot" style="background:#ffad44"></i> 目标占据</label>
<label>网格 <select id="mode"><option value="wire">线框</option><option value="solid">实体</option></select></label>
<label>点大小 <input id="size" type="range" min="1" max="8" value="3"></label>
<button id="reset">重置视角</button>
</header>
<canvas id="canvas"></canvas><footer id="info">左键拖动旋转 · 右键 / Shift+拖动平移 · 滚轮缩放 · 坐标：图像局部 mm <span id="error"></span></footer>
<script>
"use strict";
const D=__DATA__;
const $=id=>document.getElementById(id);
const cv=$('canvas'), gl=cv.getContext('webgl2',{antialias:true,alpha:false});
if(!gl){$('error').textContent='浏览器不支持 WebGL2，请用 Chrome 或 Edge。';throw Error('WebGL2 unavailable');}
const vs=`#version 300 es
in vec3 pos; uniform mat4 mvp; uniform float size; void main(){gl_Position=mvp*vec4(pos,1.);gl_PointSize=size;}`;
const fs=`#version 300 es
precision highp float; uniform vec4 col; uniform bool pointMode; out vec4 color;
void main(){if(pointMode && length(gl_PointCoord-vec2(.5))>.5)discard;color=col;}`;
function shader(kind,src){let s=gl.createShader(kind);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s;}
const prog=gl.createProgram();gl.attachShader(prog,shader(gl.VERTEX_SHADER,vs));gl.attachShader(prog,shader(gl.FRAGMENT_SHADER,fs));gl.linkProgram(prog);
if(!gl.getProgramParameter(prog,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(prog));
gl.useProgram(prog);
const loc={pos:gl.getAttribLocation(prog,'pos'),mvp:gl.getUniformLocation(prog,'mvp'),size:gl.getUniformLocation(prog,'size'),col:gl.getUniformLocation(prog,'col'),point:gl.getUniformLocation(prog,'pointMode')};
function bytes(s){let b=atob(s),u=new Uint8Array(b.length);for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);return u.buffer;}
function buf(type,arr){let b=gl.createBuffer();gl.bindBuffer(type,b);gl.bufferData(type,arr,gl.STATIC_DRAW);return b;}
function mesh(g){if(!g)return null;let f=new Uint32Array(bytes(g.f)),e=new Uint32Array(bytes(g.e));return {v:buf(gl.ARRAY_BUFFER,new Float32Array(bytes(g.v))),f:buf(gl.ELEMENT_ARRAY_BUFFER,f),e:buf(gl.ELEMENT_ARRAY_BUFFER,e),nf:f.length,ne:e.length};}
function cloud(g){let p=new Float32Array(bytes(g));return {v:buf(gl.ARRAY_BUFFER,p),count:p.length/3};}
const M={initial:mesh(D.initial),final:mesh(D.final),pred:cloud(D.pred),gt:cloud(D.gt)};
if(!M.initial){$('initial').disabled=true;}
$('info').append(' | 预测点 '+M.pred.count.toLocaleString()+'/'+D.predCount.toLocaleString()+'，目标点 '+M.gt.count.toLocaleString()+'/'+D.gtCount.toLocaleString()+(M.pred.count<D.predCount||M.gt.count<D.gtCount?'（场景采样，PLY 完整）':''));
let yaw=-.9,pitch=.40,zoom=1,pan=[0,0],drag=null;
function mul(a,b){let c=new Float32Array(16);for(let j=0;j<4;j++)for(let i=0;i<4;i++)for(let k=0;k<4;k++)c[j*4+i]+=a[k*4+i]*b[j*4+k];return c;}
function trans(x,y,z){return new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,x,y,z,1]);}
function rotX(a){let c=Math.cos(a),s=Math.sin(a);return new Float32Array([1,0,0,0,0,c,s,0,0,-s,c,0,0,0,0,1]);}
function rotY(a){let c=Math.cos(a),s=Math.sin(a);return new Float32Array([c,0,-s,0,0,1,0,0,s,0,c,0,0,0,0,1]);}
function projection(aspect){let t=D.radius*1.16*zoom, x=t*Math.max(1,aspect),y=t*Math.max(1,1/aspect),z=D.radius*8;
return new Float32Array([1/x,0,0,0,0,1/y,0,0,0,0,-1/z,0,0,0,0,1]);}
function setup(v,c,point){gl.bindBuffer(gl.ARRAY_BUFFER,v);gl.enableVertexAttribArray(loc.pos);gl.vertexAttribPointer(loc.pos,3,gl.FLOAT,false,0,0);gl.uniform4fv(loc.col,c);gl.uniform1i(loc.point,point);gl.uniform1f(loc.size,Number($('size').value)*Math.min(devicePixelRatio,2));}
function drawMesh(key,c){let m=M[key];if(!m||!$(key).checked)return;const solid=$('mode').value==='solid';setup(m.v,c,false);
gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,solid?m.f:m.e);gl.drawElements(solid?gl.TRIANGLES:gl.LINES,solid?m.nf:m.ne,gl.UNSIGNED_INT,0);}
function drawCloud(key,c){let m=M[key];if(!$(key).checked)return;setup(m.v,c,true);gl.drawArrays(gl.POINTS,0,m.count);}
function render(){
let d=Math.min(devicePixelRatio,2),w=Math.max(1,Math.round(cv.clientWidth*d)),h=Math.max(1,Math.round(cv.clientHeight*d));if(cv.width!==w||cv.height!==h){cv.width=w;cv.height=h;}
gl.viewport(0,0,w,h);gl.clearColor(.055,.084,.115,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LEQUAL);
let [x,y,z]=D.center;let m=mul(projection(w/h),mul(trans(pan[0],pan[1],0),mul(rotX(pitch),mul(rotY(yaw),trans(-x,-y,-z)))));gl.uniformMatrix4fv(loc.mvp,false,m);
drawMesh('initial',[.68,.73,.77,1]);drawMesh('final',[.41,.74,.91,1]);
drawCloud('gt',[1,.68,.26,1]);drawCloud('pred',[.14,.73,1,1]);
}
for(let k of ['initial','final','pred','gt','mode','size'])$(k).addEventListener('input',render);
$('reset').onclick=()=>{yaw=-.9;pitch=.4;zoom=1;pan=[0,0];render();};
cv.addEventListener('contextmenu',e=>e.preventDefault());
cv.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY,pan:e.button===2||e.shiftKey};cv.setPointerCapture(e.pointerId);});
cv.addEventListener('pointermove',e=>{if(!drag)return;let dx=e.clientX-drag.x,dy=e.clientY-drag.y;
if(drag.pan){let s=D.radius*2.32*zoom/Math.min(cv.clientWidth,cv.clientHeight);pan[0]+=dx*s;pan[1]-=dy*s;}else{yaw+=dx*.009;pitch=Math.max(-1.56,Math.min(1.56,pitch+dy*.009));}drag.x=e.clientX;drag.y=e.clientY;render();});
for(let k of ['pointerup','pointercancel','lostpointercapture'])cv.addEventListener(k,()=>drag=null);
cv.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(.06,Math.min(15,zoom*Math.exp(e.deltaY*.001)));render();},{passive:false});
new ResizeObserver(render).observe(cv);render();
</script></html>"""
