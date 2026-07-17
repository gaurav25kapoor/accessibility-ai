"use client";

import { Download, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useCameraStore } from "@/store/cameraStore";
import { useWhiteboardStore } from "@/store/whiteboardStore";
import { useCanvasStore } from "@/store/canvasStore";
import { strokesToSvg } from "@/lib/ai/drawing/renderer";
import type { CanvasExportFormat } from "@/hooks/useCanvas";

interface Props {
  exportCanvas: ((format?: CanvasExportFormat) => string | null) | null;
}

const download = (content: string | Blob, name: string, type?: string) => {
  const link = document.createElement("a");
  const objectUrl = content instanceof Blob ? URL.createObjectURL(content) : type ? URL.createObjectURL(new Blob([content], { type })) : "";
  link.href = objectUrl || (content as string);
  link.download = name;
  link.click();
  if (objectUrl) URL.revokeObjectURL(objectUrl);
};

const dataUrlToBytes = (dataUrl: string) => {
  const base64 = dataUrl.split(",")[1] ?? "";
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
  return bytes;
};

const exactBuffer = (view: Uint8Array): ArrayBuffer => view.buffer.slice(view.byteOffset, view.byteOffset + view.byteLength) as ArrayBuffer;

const makePdf = (jpegDataUrl: string, width = 1280, height = 720) => {
  const encoder = new TextEncoder();
  const image = dataUrlToBytes(jpegDataUrl);
  const content = `q\n${width} 0 0 ${height} 0 0 cm\n/Im0 Do\nQ\n`;
  const parts: Array<string | Uint8Array> = [];
  const offsets: number[] = [0];
  let length = 0;
  const push = (part: string | Uint8Array) => {
    parts.push(part);
    length += typeof part === "string" ? encoder.encode(part).length : part.length;
  };
  const obj = (body: string | Uint8Array, prefix: string, suffix = "\nendobj\n") => {
    offsets.push(length);
    push(prefix);
    push(body);
    push(suffix);
  };

  push("%PDF-1.4\n");
  obj("<< /Type /Catalog /Pages 2 0 R >>", "1 0 obj\n");
  obj("<< /Type /Pages /Kids [3 0 R] /Count 1 >>", "2 0 obj\n");
  obj(
    `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${width} ${height}] /Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>`,
    "3 0 obj\n",
  );
  obj(content, `4 0 obj\n<< /Length ${encoder.encode(content).length} >>\nstream\n`, "\nendstream\nendobj\n");
  obj(
    image,
    `5 0 obj\n<< /Type /XObject /Subtype /Image /Width ${width} /Height ${height} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${image.length} >>\nstream\n`,
    "\nendstream\nendobj\n",
  );

  const xref = length;
  push(
    `xref\n0 6\n0000000000 65535 f \n${offsets
      .slice(1)
      .map((value) => `${String(value).padStart(10, "0")} 00000 n `)
      .join("\n")}\ntrailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF`,
  );

  const blobParts = parts.map((part) => (typeof part === "string" ? exactBuffer(encoder.encode(part)) : exactBuffer(part)));
  return new Blob(blobParts, { type: "application/pdf" });
};

export function ExportButton({ exportCanvas }: Props) {
  const camera = useCameraStore((state) => state.isActive);
  const drawing = useWhiteboardStore((state) => state.isDrawing);
  const finished = useWhiteboardStore((state) => state.finished);
  const open = useWhiteboardStore((state) => state.exportDialogOpen);
  const setOpen = useWhiteboardStore((state) => state.setExportDialogOpen);
  const resume = useWhiteboardStore((state) => state.continueDrawing);
  const strokes = useCanvasStore((state) => state.strokes);
  const replay = useCanvasStore((state) => state.replay);
  const clear = useCanvasStore((state) => state.clear);
  const allowed = Boolean(exportCanvas) && !drawing && (!camera || finished);

  return (
    <>
      <div className="flex flex-col gap-3 rounded-[2rem] border border-border/80 bg-background/90 p-5 shadow-sm">
        <p className="text-sm uppercase tracking-[.24em] text-slate-500">Export</p>
        <p className="text-sm leading-6 text-slate-600">
          Stop the camera or finish the session to export PNG, JPEG, SVG, PDF, or replay-ready JSON.
        </p>
        <Button onClick={() => setOpen(true)} disabled={!allowed}>
          <Download size={16} />
          {drawing ? "Finish stroke first" : camera && !finished ? "Stop camera first" : "Export drawing"}
        </Button>
      </div>

      {open && allowed ? (
        <div role="dialog" aria-modal="true" aria-labelledby="export-title" className="fixed inset-0 z-50 grid place-items-center bg-slate-950/70 p-4">
          <div className="w-full max-w-md rounded-[2rem] bg-white p-6 shadow-2xl">
            <div className="flex items-center justify-between">
              <h2 id="export-title" className="text-xl font-semibold">Export whiteboard</h2>
              <button onClick={() => setOpen(false)} aria-label="Close"><X /></button>
            </div>
            <div className="mt-6 grid gap-3">
              <Button onClick={() => { const value = exportCanvas?.("png"); if (value) download(value, "gesture-whiteboard.png"); }}>Export PNG</Button>
              <Button variant="outline" onClick={() => { const value = exportCanvas?.("jpeg"); if (value) download(value, "gesture-whiteboard.jpg"); }}>Export JPEG</Button>
              <Button variant="outline" onClick={() => download(strokesToSvg(strokes), "gesture-whiteboard.svg", "image/svg+xml")}>Export SVG</Button>
              <Button variant="outline" onClick={() => { const value = exportCanvas?.("jpeg"); if (value) download(makePdf(value), "gesture-whiteboard.pdf"); }}>Export PDF</Button>
              <Button variant="outline" onClick={() => download(JSON.stringify({ version: 1, updatedAt: Date.now(), canvas: { width: 1280, height: 720 }, strokes, replay }, null, 2), "gesture-whiteboard.json", "application/json")}>Export JSON + Replay</Button>
              <Button variant="outline" onClick={resume}>Continue Drawing</Button>
              <Button variant="outline" onClick={() => { clear(); setOpen(false); }}>Clear Canvas</Button>
            </div>
          </div>
        </div>
      ) : null}
    </>
  );
}
