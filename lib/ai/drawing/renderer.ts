import type { Stroke } from "@/types/whiteboard";

const point = (stroke: Stroke, index: number, width: number, height: number) => ({
  x: stroke.points[index].x * width,
  y: stroke.points[index].y * height,
});

export function renderStroke(ctx: CanvasRenderingContext2D, stroke: Stroke, width: number, height: number) {
  if (!stroke.points.length || stroke.tool === "pointer" || stroke.tool === "eraser") return;
  const start = point(stroke, 0, width, height), end = point(stroke, stroke.points.length - 1, width, height);
  ctx.save(); ctx.strokeStyle = stroke.color; ctx.fillStyle = stroke.color; ctx.lineWidth = stroke.width;
  ctx.lineCap = stroke.tool === "pencil" ? "butt" : "round"; ctx.lineJoin = "round";
  ctx.globalAlpha = stroke.tool === "highlighter" ? .28 : stroke.tool === "marker" ? .72 : 1;
  ctx.beginPath();
  if (stroke.tool === "line") { ctx.moveTo(start.x,start.y); ctx.lineTo(end.x,end.y); }
  else if (stroke.tool === "rectangle") ctx.rect(start.x,start.y,end.x-start.x,end.y-start.y);
  else if (stroke.tool === "circle") { const cx=(start.x+end.x)/2,cy=(start.y+end.y)/2; ctx.ellipse(cx,cy,Math.abs(end.x-start.x)/2,Math.abs(end.y-start.y)/2,0,0,Math.PI*2); }
  else if (stroke.tool === "arrow") {
    ctx.moveTo(start.x,start.y); ctx.lineTo(end.x,end.y); const angle=Math.atan2(end.y-start.y,end.x-start.x), size=Math.max(12,stroke.width*3);
    ctx.moveTo(end.x,end.y); ctx.lineTo(end.x-size*Math.cos(angle-.5),end.y-size*Math.sin(angle-.5));
    ctx.moveTo(end.x,end.y); ctx.lineTo(end.x-size*Math.cos(angle+.5),end.y-size*Math.sin(angle+.5));
  } else {
    ctx.moveTo(start.x,start.y);
    for(let i=1;i<stroke.points.length-1;i++){ const p=point(stroke,i,width,height), n=point(stroke,i+1,width,height); ctx.quadraticCurveTo(p.x,p.y,(p.x+n.x)/2,(p.y+n.y)/2); }
    if(stroke.points.length>1) ctx.lineTo(end.x,end.y);
  }
  ctx.stroke(); ctx.restore();
}

export function renderBoard(ctx: CanvasRenderingContext2D, strokes: Stroke[], current: Stroke | null, width: number, height: number, background = "#020617", viewport={zoom:1,panX:0,panY:0}) {
  const previous = ctx.getTransform();
  ctx.save(); ctx.setTransform(1,0,0,1,0,0); ctx.clearRect(0,0,ctx.canvas.width,ctx.canvas.height); ctx.restore();
  ctx.save(); ctx.setTransform(previous); ctx.fillStyle=background; ctx.fillRect(0,0,width,height); ctx.restore();
  ctx.save();ctx.translate(viewport.panX,viewport.panY);ctx.scale(viewport.zoom,viewport.zoom);
  strokes.forEach((stroke)=>renderStroke(ctx,stroke,width,height)); if(current) renderStroke(ctx,current,width,height);ctx.restore();
}

function strokeToSvgPath(stroke: Stroke, width: number, height: number) {
  if (!stroke.points.length) return "";
  const p = (index: number) => point(stroke, index, width, height);
  const start = p(0);
  if (stroke.points.length === 1) return `M ${start.x} ${start.y} L ${start.x + 0.01} ${start.y + 0.01}`;
  const parts = [`M ${start.x} ${start.y}`];
  for (let index = 1; index < stroke.points.length - 1; index += 1) {
    const current = p(index), next = p(index + 1);
    parts.push(`Q ${current.x} ${current.y} ${(current.x + next.x) / 2} ${(current.y + next.y) / 2}`);
  }
  const end = p(stroke.points.length - 1);
  parts.push(`L ${end.x} ${end.y}`);
  return parts.join(" ");
}

export function strokesToSvg(strokes: Stroke[], width=1280, height=720) {
  const escape=(v:string)=>v.replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&apos;"}[c]!));
  const body=strokes.map(s=>{ const pts=s.points.map(p=>`${p.x*width},${p.y*height}`); if(!pts.length)return "";
    if (s.tool === "pointer" || s.tool === "eraser") return "";
    const common=`fill="none" stroke="${escape(s.color)}" stroke-width="${s.width}" stroke-linecap="round" stroke-linejoin="round" opacity="${s.tool==="highlighter"?.28:s.tool==="marker"?.72:1}"`;
    const a=s.points[0],b=s.points.at(-1)!;
    if(s.tool==="rectangle")return `<rect x="${Math.min(a.x,b.x)*width}" y="${Math.min(a.y,b.y)*height}" width="${Math.abs(b.x-a.x)*width}" height="${Math.abs(b.y-a.y)*height}" ${common}/>`;
    if(s.tool==="circle")return `<ellipse cx="${(a.x+b.x)*width/2}" cy="${(a.y+b.y)*height/2}" rx="${Math.abs(b.x-a.x)*width/2}" ry="${Math.abs(b.y-a.y)*height/2}" ${common}/>`;
    if(s.tool==="line")return `<line x1="${a.x*width}" y1="${a.y*height}" x2="${b.x*width}" y2="${b.y*height}" ${common}/>`;
    if(s.tool==="arrow"){const sx=a.x*width,sy=a.y*height,ex=b.x*width,ey=b.y*height,angle=Math.atan2(ey-sy,ex-sx),size=Math.max(12,s.width*3);return `<path d="M ${sx} ${sy} L ${ex} ${ey} M ${ex} ${ey} L ${ex-size*Math.cos(angle-.5)} ${ey-size*Math.sin(angle-.5)} M ${ex} ${ey} L ${ex-size*Math.cos(angle+.5)} ${ey-size*Math.sin(angle+.5)}" ${common}/>`}
    return `<path d="${strokeToSvgPath(s,width,height)}" ${common}/>`; }).join("");
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}"><rect width="100%" height="100%" fill="#020617"/>${body}</svg>`;
}
