#!/usr/bin/env node
/**
 * Cross-platform launcher for the PaddleOCR backend.
 *
 * Selects the backend venv from OCR_DEVICE, then runs main.py inside backend/
 * so uvicorn's reloader can import "main:app".
 *
 * Flags (cross-platform, no shell env syntax needed):
 *   --debug   → sets DEBUG_DUMP=1        (write pipeline step dumps)
 *   --force   → sets DEBUG_DUMP_FORCE=1  (re-dump even if already saved)
 * Any variable already set in the shell is also inherited.
 */
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { configuredValue } from "./runtime-transport.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const repoRoot = join(__dirname, "..");
const backendDir = join(repoRoot, "backend");
const isWin = process.platform === "win32";

function venvPython(name) {
  return isWin
    ? join(backendDir, name, "Scripts", "python.exe")
    : join(backendDir, name, "bin", "python");
}

const device = configuredValue(repoRoot, "OCR_DEVICE", "auto", {
  preserveEmpty: true,
}).trim().toLowerCase();
const auto = ["", "auto", "default"].includes(device);
const gpuRequested = device.startsWith("gpu");
const cpuPython = venvPython(".venv");
const gpuPython = venvPython(".venv-gpu");
let python = gpuRequested || (auto && existsSync(gpuPython))
  ? gpuPython
  : cpuPython;

if (!existsSync(python)) {
  if (gpuRequested || device === "cpu") {
    const manifest = gpuRequested ? "requirements-gpu-cu126.txt" : "requirements.txt";
    console.error(
      `[run-ocr] OCR_DEVICE=${device} requires ${python}. ` +
        `Create that environment and install backend/${manifest}.`
    );
    process.exit(1);
  }

  const missingPython = python;
  python = isWin ? "py" : "python3";
  console.warn(
    `\n[run-ocr] No virtualenv found at ${missingPython}\n` +
      `[run-ocr] Falling back to system "${python}". Create the venv first:\n` +
      (isWin
        ? `           cd backend\n` +
          `           py -m venv .venv\n` +
          `           .venv\\Scripts\\python -m pip install -r requirements.txt\n\n`
        : `           cd backend\n` +
          `           python3 -m venv .venv\n` +
          `           .venv/bin/python -m pip install -r requirements.txt\n\n`)
  );
}

const argv = process.argv.slice(2);
const env = { ...process.env };
if (argv.includes("--debug")) env.DEBUG_DUMP = "1";
if (argv.includes("--force")) {
  env.DEBUG_DUMP = "1";
  env.DEBUG_DUMP_FORCE = "1";
}

const child = spawn(python, ["main.py"], {
  cwd: backendDir,
  stdio: "inherit",
  env,
  shell: false,
});

child.on("error", (err) => {
  console.error(`[run-ocr] Failed to start Python: ${err.message}`);
  process.exit(1);
});
child.on("exit", (code) => process.exit(code ?? 0));
