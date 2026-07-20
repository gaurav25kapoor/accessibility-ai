import type { NextConfig } from "next";
import path from "path";
import fs from "fs";

/**
 * Copy ORT WASM worker files to /public/ort/ so they are served as static
 * assets and satisfy the COEP `require-corp` policy without requiring a CDN.
 * This runs at config evaluation time (before the build starts).
 */
function copyOrtWasmFiles() {
  const distDir = path.join(
    process.cwd(),
    "node_modules",
    "onnxruntime-web",
    "dist",
  );
  const publicOrtDir = path.join(process.cwd(), "public", "ort");

  if (!fs.existsSync(publicOrtDir)) {
    fs.mkdirSync(publicOrtDir, { recursive: true });
  }

  const filesToCopy = fs.readdirSync(distDir).filter(
    (f) =>
      f.endsWith(".wasm") ||
      f.endsWith(".mjs") ||
      /^ort\.wasm.*\.js$/.test(f),
  );

  for (const file of filesToCopy) {
    const src = path.join(distDir, file);
    const dest = path.join(publicOrtDir, file);
    // Only copy when the source is newer to avoid redundant I/O.
    const srcMtime = fs.statSync(src).mtimeMs;
    const destMtime = fs.existsSync(dest) ? fs.statSync(dest).mtimeMs : 0;
    if (srcMtime > destMtime) {
      fs.copyFileSync(src, dest);
    }
  }
}

try {
  copyOrtWasmFiles();
} catch (err) {
  // Non-fatal — the browser will fall back to single-threaded WASM.
  console.warn("[next.config] Could not copy ORT WASM files:", err);
}

const nextConfig: NextConfig = {
  // Silence the "webpack config without turbopack config" error in Next.js 16.
  turbopack: {
    root: process.cwd(),
  },

  // ── Security headers ───────────────────────────────────────────────────────
  // COOP + COEP are required to unlock SharedArrayBuffer, which ONNX Runtime
  // Web uses for multi-threaded WASM execution.
  async headers() {
    return [
      {
        // Apply to every route.
        source: "/(.*)",
        headers: [
          {
            key: "Cross-Origin-Opener-Policy",
            value: "same-origin",
          },
          {
            key: "Cross-Origin-Embedder-Policy",
            value: "require-corp",
          },
        ],
      },
      {
        // Allow our locally-served ORT WASM assets to be loaded from workers.
        source: "/ort/:path*",
        headers: [
          {
            key: "Cross-Origin-Resource-Policy",
            value: "same-site",
          },
        ],
      },
      {
        // Allow model files to be streamed / fetched cross-origin if needed.
        source: "/models/:path*",
        headers: [
          {
            key: "Cross-Origin-Resource-Policy",
            value: "same-site",
          },
        ],
      },
    ];
  },
};

export default nextConfig;
