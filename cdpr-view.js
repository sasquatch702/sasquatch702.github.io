// Interactive view of the MuJoCo 3.3.7 scene and its recorded 50 Hz trajectory.
(async function () {
'use strict';
const el=id=>document.getElementById(id);
let canvas=el('robot-view');
const bar=el('playhead'), play=el('run-toggle'), status=el('view-status');
const {sin,cos,hypot,PI}=Math;
const add=(a,b)=>a.map((v,i)=>v+b[i]), sub=(a,b)=>a.map((v,i)=>v-b[i]);
const mul=(a,k)=>a.map(v=>v*k), dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const unit=a=>mul(a,1/Math.max(1e-12,hypot(...a)));
const cross=([a,b,c],[x,y,z])=>[b*z-c*y,c*x-a*z,a*y-b*x];
const rot=(m,p)=>[dot(m,p),m[3]*p[0]+m[4]*p[1]+m[5]*p[2],m[6]*p[0]+m[7]*p[1]+m[8]*p[2]];
const identity=[1,0,0,0,1,0,0,0,1], zero=[0,0,0];
const tr=(r,p)=>[r[0],r[3],r[6],0,r[1],r[4],r[7],0,r[2],r[5],r[8],0,...p,1];
const clamp=(v,l,h)=>Math.max(l,Math.min(h,v));
function quaternion([w,x,y,z]) {
 return [1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
  2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
  2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)];
}
// Each transform is either the world, the platform, or one of the eight changing tendon spans.
function poseAt(data,t) {
 const u=t/data.dt, i=Math.min(Math.floor(u),data.poses.length-2);
 const p=data.poses[i].map((v,k)=>v+(data.poses[i+1][k]-v)*(u-i));
 const r=quaternion(unit(p.slice(3))), pos=p.slice(0,3);
 const transforms=[...tr(identity,zero),...tr(r,pos)];
 for (const [a,b] of data.spans) {
  const end=add(pos,rot(r,b)), z=mul(sub(end,a),0.5);
  const x=unit(cross(z,Math.abs(z[2])<0.9*hypot(...z)?[0,0,1]:[0,1,0]));
  transforms.push(...x,0,...unit(cross(z,x)),0,...z,0,...add(a,z),1);
 }
 return {pos,transforms:new Float32Array(transforms)};
}
function mesh(data,quality) {
 const out=[];
 function geom([body,type,size,origin,mat,color]) {
  const vert=(p,n)=>out.push(...add(origin,rot(mat,p)),...rot(mat,n),...color,body);
  const face=(a,b,c,d,na,nb=na,nc=na,nd=na)=>{
   vert(a,na);vert(b,nb);vert(c,nc);vert(a,na);vert(c,nc);vert(d,nd);
  };
  if(type===6) {
   for(let axis=0;axis<3;axis++) for(const sign of [-1,1]) {
    const n=[0,0,0]; n[axis]=sign;
    function corner(i,j) {
     const v=n.slice();v[(axis+1)%3]=i;v[(axis+2)%3]=j;
     return v.map((x,k)=>x*size[k]);
    }
    face(corner(-1,-1),corner(1,-1),corner(1,1),corner(-1,1),n);
   }
   return;
  }
  const sphere=type===2, steps=sphere?quality:quality*2;
  const radius=size[0], half=size[2];
  for(let i=0;i<steps;i++){
   const a=2*PI*i/steps,b=2*PI*(i+1)/steps;
   const at=(theta,phi)=>[cos(theta)*cos(phi),sin(theta)*cos(phi),sin(phi)];
   if(sphere){
    for(let j=0;j<steps/2;j++){
     const u=2*PI*j/steps-PI/2,v=u+2*PI/steps;
     const n=[at(a,u),at(b,u),at(b,v),at(a,v)];
     face(...n.map(q=>mul(q,radius)),...n);
    }
   } else {
    const n=at(a,0),m=at(b,0),A=mul(n,radius),B=mul(m,radius);
    const top=[0,0,half],bottom=[0,0,-half];
    face(add(A,top),add(B,top),add(B,bottom),add(A,bottom),n,m,m,n);
    for(const k of [1,-1]){
     const cap=[0,0,half*k], normal=[0,0,k];
     vert(cap,normal);vert(add(A,cap),normal);vert(add(B,cap),normal);
    }
   }
  }
 }
 data.parts.forEach(geom);
 data.spans.forEach(([, ,r,c],i)=>geom([i+2,5,[r,r,1],zero,identity,c]));
 return new Float32Array(out);
}
function webgl(gl,data) {
 const vertex=`#version 300 es
 layout(location=0) in vec3 position;
 layout(location=1) in vec3 normal;
 layout(location=2) in vec3 color;
 layout(location=3) in float body;
 uniform mat4 model[10];
 uniform mat3 camera;
 uniform vec3 eye;
 uniform vec2 focal;
 uniform bool depthPass;
 out vec3 n, base, lightPos;
 void main(){
   mat4 m=model[int(body)];
   vec3 p=(m*vec4(position,1.)).xyz;
   n=normalize(mat3(m)*normal);
   base=color;
   lightPos=vec3((p.xy+vec2(-.15,.20)*p.z)*1.84, .75-p.z*3.);
   if(depthPass) gl_Position=vec4(lightPos,1.);
   else {
     vec3 q=camera*(p-eye);
     gl_Position=vec4(q.xy*focal,-1.001*q.z-.006,-q.z);
   }
 }`;
 const fragment=`#version 300 es
 precision highp float;
 in vec3 n,base,lightPos;
 uniform vec3 head;
 uniform highp sampler2DShadow shadows;
 uniform bool depthPass;
 out vec4 result;
 void main(){
   if(depthPass){result=vec4(1.);return;}
   vec3 N=normalize(n);
   vec3 a=normalize(vec3(.15,-.2,1.)),b=normalize(vec3(-.55,.48,.8));
   vec3 lookup=lightPos*.5+.5;
   float lit=texture(shadows,lookup-vec3(0.,0.,.0012));
   vec3 diffuse=vec3(.38,.38,.4)+.55*max(dot(head,N),0.)
    +vec3(.5,.47,.42)*max(dot(a,N),0.)*lit
    +vec3(.33,.38,.43)*max(dot(b,N),0.);
   float spec=.08*pow(max(dot(head,N),0.),51.)
    +.051*lit*pow(max(dot(normalize(a+head),N),0.),51.);
   result=vec4(base*diffuse+spec,1.);
 }`;
 const program=gl.createProgram();
 for(const [kind,src] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]){
  const shader=gl.createShader(kind);gl.shaderSource(shader,src);gl.compileShader(shader);
  if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(shader));
  gl.attachShader(program,shader);
 }
 gl.linkProgram(program);
 if(!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
 gl.useProgram(program);
 const U={};
 for(const name of ['model[0]','eye','head','focal','camera','depthPass']) U[name]=gl.getUniformLocation(program,name);
 const v=mesh(data,16);
 gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ARRAY_BUFFER,v,gl.STATIC_DRAW);
 for(let i=0;i<4;i++){gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,i===3?1:3,gl.FLOAT,false,40,i*12);}
 const tex=gl.createTexture(), fb=gl.createFramebuffer(), S=1024;
 gl.bindTexture(gl.TEXTURE_2D,tex);
 gl.texStorage2D(gl.TEXTURE_2D,1,gl.DEPTH_COMPONENT24,S,S);
 for(const [param,value] of [[gl.TEXTURE_MIN_FILTER,gl.LINEAR],[gl.TEXTURE_MAG_FILTER,gl.LINEAR],
 [gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE],[gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE],
 [gl.TEXTURE_COMPARE_MODE,gl.COMPARE_REF_TO_TEXTURE]])gl.texParameteri(gl.TEXTURE_2D,param,value);
 gl.bindFramebuffer(gl.FRAMEBUFFER,fb);
 gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.TEXTURE_2D,tex,0);
 gl.drawBuffers([gl.NONE]);gl.readBuffer(gl.NONE);
 gl.enable(gl.DEPTH_TEST);gl.clearColor(0,0,0,0);
 // A separate texture keeps the shadow pass free of feedback loops.
 const spare=gl.createTexture();
 gl.bindTexture(gl.TEXTURE_2D,spare);gl.texStorage2D(gl.TEXTURE_2D,1,gl.DEPTH_COMPONENT24,1,1);
 gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_COMPARE_MODE,gl.COMPARE_REF_TO_TEXTURE);
 return ({transforms,eye,right,up,back,focal})=>{
  gl.uniformMatrix4fv(U['model[0]'],false,transforms);
  gl.uniformMatrix3fv(U.camera,false,[0,1,2].flatMap(i=>[right[i],up[i],back[i]]));
  gl.uniform3fv(U.head,back);gl.uniform3fv(U.eye,eye);
  gl.uniform2f(U.focal,focal*canvas.height/canvas.width,focal);
  for(const depth of [true,false]){
   gl.bindTexture(gl.TEXTURE_2D,depth?spare:tex);
   gl.bindFramebuffer(gl.FRAMEBUFFER,depth?fb:null);
   gl.uniform1i(U.depthPass,depth?1:0);
   gl.viewport(0,0,depth?S:canvas.width,depth?S:canvas.height);
   gl.clear(gl.DEPTH_BUFFER_BIT|(depth?0:gl.COLOR_BUFFER_BIT));
   gl.drawArrays(gl.TRIANGLES,0,v.length/10);
  }
 };
}
// Depth-buffered renderer for browsers without WebGL 2.
function software(data){
 const ctx=canvas.getContext('2d'), vertices=mesh(data,8), screen=new Float32Array(vertices.length/2);
 let depth,pixels;
 return ({transforms:M,eye,right,up,back,focal})=>{
  const w=canvas.width,h=canvas.height,scale=h*focal/2;
  if(!pixels||pixels.width!==w||pixels.height!==h){
   pixels=ctx.createImageData(w,h);depth=new Float32Array(w*h);
  }
  const rgba=pixels.data;
  depth.fill(0);rgba.fill(0);
  for(let k=0,s=0;k<vertices.length;k+=10,s+=5){
   const j=16*vertices[k+9],x=vertices[k],y=vertices[k+1],z=vertices[k+2];
   const X=M[j]*x+M[j+4]*y+M[j+8]*z+M[j+12]-eye[0];
   const Y=M[j+1]*x+M[j+5]*y+M[j+9]*z+M[j+13]-eye[1];
   const Z=M[j+2]*x+M[j+6]*y+M[j+10]*z+M[j+14]-eye[2];
   const d=-1/(X*back[0]+Y*back[1]+Z*back[2]);
   screen[s]=w/2+(X*right[0]+Y*right[1]+Z*right[2])*scale*d;
   screen[s+1]=h/2-(X*up[0]+Y*up[1]+Z*up[2])*scale*d;
   screen[s+2]=d;
   const a=vertices[k+3],b=vertices[k+4],c=vertices[k+5];
   const nx=M[j]*a+M[j+4]*b+M[j+8]*c,ny=M[j+1]*a+M[j+5]*b+M[j+9]*c,nz=M[j+2]*a+M[j+6]*b+M[j+10]*c;
   const facing=nx*back[0]+ny*back[1]+nz*back[2];
   screen[s+3]=.38+.55*Math.max(facing,0)+.46*Math.max(.15*nx-.2*ny+nz,0)+.36*Math.max(-.5*nx+.44*ny+.74*nz,0);
   screen[s+4]=nx*X+ny*Y+nz*Z;
  }
  for(let i=0;i<screen.length;i+=15){
   if(screen[i+4]>0&&screen[i+9]>0&&screen[i+14]>0)continue;
   const ax=screen[i],ay=screen[i+1],az=screen[i+2],bx=screen[i+5],by=screen[i+6],bz=screen[i+7],cx=screen[i+10],cy=screen[i+11],cz=screen[i+12];
   if(Math.min(az,bz,cz)<=0)continue;
   const den=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy);
   if(Math.abs(den)<.0001)continue;
   const l=Math.max(0,Math.ceil(Math.min(ax,bx,cx))),r=Math.min(w-1,Math.max(ax,bx,cx));
   const top=Math.max(0,Math.ceil(Math.min(ay,by,cy))),bottom=Math.min(h-1,Math.max(ay,by,cy));
   const k=i*2+6,light=(screen[i+3]+screen[i+8]+screen[i+13])*85;
   const red=vertices[k]*light,green=vertices[k+1]*light,blue=vertices[k+2]*light;
   for(let y=top;y<=bottom;y++)for(let x=l;x<=r;x++){
    const a=((by-cy)*(x-cx)+(cx-bx)*(y-cy))/den,b=((cy-ay)*(x-cx)+(ax-cx)*(y-cy))/den;
    if(a<0||b<0||a+b>1)continue;
    const z=a*az+b*bz+(1-a-b)*cz,j=y*w+x;
    if(z<=depth[j])continue;
    depth[j]=z;rgba[j*4]=red;rgba[j*4+1]=green;rgba[j*4+2]=blue;rgba[j*4+3]=255;
   }
  }
  ctx.putImageData(pixels,0,0);
 };
}
try {
 const response=await fetch('cdpr-scene.json');
 if(!response.ok)throw Error('Scene unavailable');
 const data=await response.json(),duration=(data.poses.length-1)*data.dt;
 let gl,render;
 try {
  gl=canvas.getContext('webgl2',{alpha:true,antialias:true});
  if(gl)render=webgl(gl,data);
 } catch (failure) {
  const fresh=canvas.cloneNode(false);
  canvas.replaceWith(fresh);canvas=fresh;gl=null;
 }
 if(!render)render=software(data);
 let time=0,yaw,pitch,distance,follow=false,playing=el('motion').dataset.playing==='true';
 let visible=false,last=0,raf=0;
 const target=[0,0,.215];
 function reset(){
  const [x,y,z]=sub(data.camera,target);
  yaw=Math.atan2(x,-y);pitch=Math.atan2(z,hypot(x,y));distance=hypot(x,y,z);follow=false;
  update();
 }
 function draw(){
  const pose=poseAt(data,time);
  const right=[cos(yaw),sin(yaw),0],back=[sin(yaw)*cos(pitch),-cos(yaw)*cos(pitch),sin(pitch)];
  const up=cross(back,right),eye=add(follow?pose.pos:target,mul(back,distance));
  render({...pose,right,back,up,eye,focal:1/Math.tan(PI*data.fovy/360)});
  bar.value=time;
  el('elapsed').textContent=time.toFixed(1)+' / '+duration.toFixed(1)+' s';
 }
 function tick(now){
  raf=0;
  if(!playing||!visible||document.hidden){last=0;return;}
  if(!last||now-last>(gl?16:44)){
   time=(time+(last?Math.min(120,now-last)/1000:0))%duration;
   last=now;draw();
  }
  raf=requestAnimationFrame(tick);
 }
 function update(){
  last=0;draw();
  play.textContent=playing?'Pause':'Play';
  el('track').setAttribute('aria-pressed',String(follow));
  el('track').textContent=follow?'Full frame':'Follow platform';
  if(playing&&visible&&!raf&&!document.hidden)raf=requestAnimationFrame(tick);
 }
 function resize(){
  const w=Math.min(gl?1560:960,Math.round(canvas.clientWidth*Math.min(2,Math.max(gl?1:2,devicePixelRatio||1))));
  if(!w)return;
  if(w!==canvas.width){canvas.width=w;canvas.height=Math.round(w*.75);}
  draw();
 }
 function zoom(f){distance=clamp(distance*f,.095,3.4);draw();}
 function orbit(dx,dy){
  yaw-=dx;pitch=clamp(pitch+dy,-1.55,1.57);draw();
 }
 const pointers=new Map();
 const gap=()=>{const [a,b]=[...pointers.values()];return hypot(a.x-b.x,a.y-b.y);};
 canvas.addEventListener('pointerdown',e=>{
  if(e.button!==0)return;
  pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});
  canvas.setPointerCapture(e.pointerId);canvas.classList.add('dragging');
 });
 canvas.addEventListener('pointermove',e=>{
  const old=pointers.get(e.pointerId);if(!old)return;
  const start=pointers.size===2?gap():0;
  pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});
  if(pointers.size===2){if(start>2&&gap()>2)zoom(start/gap());}
  else if(pointers.size===1)orbit((e.clientX-old.x)*5/canvas.clientWidth,(e.clientY-old.y)*3.5/canvas.clientHeight);
 });
 for(const type of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(type,e=>{
  pointers.delete(e.pointerId);if(!pointers.size)canvas.classList.remove('dragging');
 });
 canvas.addEventListener('wheel',e=>{
  if(!e.deltaY)return;
  const delta=clamp(e.deltaY*(e.deltaMode?18:1),-240,240);
  if((distance===3.4&&delta>0)||(distance===.095&&delta<0))return;
  e.preventDefault();zoom(Math.exp(delta*(e.ctrlKey ? .01 : .002)));
 },{passive:false});
 canvas.ondblclick=reset;
 el('zoom-in').onclick=()=>zoom(.79);el('zoom-out').onclick=()=>zoom(1/.79);
 el('home-view').onclick=reset;
 el('track').onclick=()=>{if(follow){reset();return;}follow=true;distance=.19;pitch=.49;update();};
 play.onclick=()=>{playing=!playing;if(time>=duration)time=0;update();};
 bar.max=duration;bar.oninput=()=>{playing=false;time=Number(bar.value);update();};
 canvas.onkeydown=e=>{
  const actions={ArrowLeft:()=>orbit(.15,0),ArrowRight:()=>orbit(-.15,0),
   ArrowDown:()=>orbit(0,-.12),ArrowUp:()=>orbit(0,.12),'+':()=>zoom(.82),'=':()=>zoom(.82),
   '-':()=>zoom(1/.82),' ':()=>play.click(),Home:reset,r:reset};
  if(Object.hasOwn(actions,e.key)){e.preventDefault();actions[e.key]();}
 };
 el('motion').addEventListener('click',()=>{playing=el('motion').dataset.playing==='true';update();});
 const viewer=el('interactive');
 viewer.hidden=false;el('replay-fallback').hidden=true;status.hidden=true;
 reset();resize();
 new ResizeObserver(resize).observe(canvas);
 new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;update();}).observe(viewer);
 document.addEventListener('visibilitychange',update);
 canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();visible=false;});
 canvas.addEventListener('webglcontextrestored',()=>{render=webgl(gl,data);visible=true;update();});
} catch (error){
 console.error(error);
 el('interactive').hidden=true;el('replay-fallback').hidden=false;
 status.hidden=false;status.textContent='3D view unavailable. Showing the recorded MuJoCo replay.';
}
})();
