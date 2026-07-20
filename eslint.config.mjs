import { defineConfig, globalIgnores } from "eslint/config";
import nextVitals from "eslint-config-next/core-web-vitals";
import nextTs from "eslint-config-next/typescript";

const eslintConfig = defineConfig([
  ...nextVitals,
  ...nextTs,
  // Override default ignores of eslint-config-next.
  globalIgnores([
    // Default ignores of eslint-config-next:
    ".next/**",
    "out/**",
    "build/**",
    "next-env.d.ts",
    // Non-application artifacts that otherwise make `npm run lint` crawl
    // generated bundles, Python environments, datasets, and model exports.
    "node_modules/**",
    "public/ort/**",
    "ai/.venv/**",
    "ai/dataset/**",
    "ai/dataset_v2/**",
    "ai/models/**",
    "ai/exports/**",
    "ai/runs/**",
    "ai/logs/**",
  ]),
]);

export default eslintConfig;
