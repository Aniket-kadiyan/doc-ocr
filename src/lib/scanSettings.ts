/** Browser-local options that alter automatic drawing scans. */

const GDT_KEY = "doc_ocr_scan_gdt";
const SLANTED_KEY = "doc_ocr_scan_slanted";
export const SCAN_SETTINGS_EVENT = "scan-settings-changed";

let gdtInMemory = true;
let slantedInMemory = true;

export function isGdtScanEnabled(): boolean {
  if (typeof window === "undefined") return true;
  try {
    const stored = localStorage.getItem(GDT_KEY);
    return stored == null ? gdtInMemory : stored !== "0";
  } catch {
    return gdtInMemory;
  }
}

export function setGdtScanEnabled(enabled: boolean): void {
  if (typeof window === "undefined") return;
  gdtInMemory = enabled;
  try {
    localStorage.setItem(GDT_KEY, enabled ? "1" : "0");
  } catch {
    // Private/locked-down browsers retain the setting for this page only.
  }
  window.dispatchEvent(new CustomEvent(SCAN_SETTINGS_EVENT));
}

export function isSlantedScanEnabled(): boolean {
  if (typeof window === "undefined") return true;
  try {
    const stored = localStorage.getItem(SLANTED_KEY);
    return stored == null ? slantedInMemory : stored !== "0";
  } catch {
    return slantedInMemory;
  }
}

export function setSlantedScanEnabled(enabled: boolean): void {
  if (typeof window === "undefined") return;
  slantedInMemory = enabled;
  try {
    localStorage.setItem(SLANTED_KEY, enabled ? "1" : "0");
  } catch {
    // Private/locked-down browsers retain the setting for this page only.
  }
  window.dispatchEvent(new CustomEvent(SCAN_SETTINGS_EVENT));
}

const EUROPEAN_DECIMALS_KEY = "doc_ocr_european_decimals";
let europeanDecimalsInMemory = false;

/** Drawings write decimals with a comma ("78,9" is 78.9). */
export function isEuropeanDecimalsEnabled(): boolean {
  if (typeof window === "undefined") return europeanDecimalsInMemory;
  try {
    const stored = localStorage.getItem(EUROPEAN_DECIMALS_KEY);
    return stored == null ? europeanDecimalsInMemory : stored === "1";
  } catch {
    return europeanDecimalsInMemory;
  }
}

export function setEuropeanDecimalsEnabled(enabled: boolean): void {
  europeanDecimalsInMemory = enabled;
  if (typeof window === "undefined") return;
  try {
    localStorage.setItem(EUROPEAN_DECIMALS_KEY, enabled ? "1" : "0");
  } catch {
    // Private/locked-down browsers retain the setting for this page only.
  }
  window.dispatchEvent(new CustomEvent(SCAN_SETTINGS_EVENT));
}
