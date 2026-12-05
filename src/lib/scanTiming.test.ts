import { afterEach, expect, it, vi } from "vitest";
import { fetchWithRequestId } from "@/lib/requestDiagnostics";
import { ScanTiming } from "@/lib/scanTiming";

vi.mock("@/lib/paddleOcrClient", () => ({ getOcrApiUrl: () => "http://localhost:8000" }));
vi.mock("@/lib/requestDiagnostics", () => ({ fetchWithRequestId: vi.fn(async () => new Response()) }));

afterEach(() => vi.restoreAllMocks());

it("sends one summary from scan start through the saved balloons", () => {
  let elapsed = 100;
  vi.spyOn(performance, "now").mockImplementation(() => elapsed);
  const timing = new ScanTiming("page");
  timing.step("render");
  elapsed += 20;
  timing.step("encode");
  elapsed += 50;
  timing.step("submit");
  timing.job("job-a");
  elapsed += 30;
  timing.step("wait");
  elapsed += 900;
  timing.step("save");
  elapsed += 100;
  timing.added(3);
  timing.finish("succeeded");
  elapsed += 2000;
  timing.finish("failed");

  const calls = vi.mocked(fetchWithRequestId).mock.calls;
  expect(calls).toHaveLength(1);
  expect(calls[0][0]).toBe("http://localhost:8000/ocr/scan-timing");
  expect(JSON.parse(String(calls[0][1]?.body))).toEqual({
    scope: "page",
    status: "succeeded",
    balloons: 3,
    job_ids: ["job-a"],
    steps: [
      { step: "render", ms: 20 },
      { step: "encode", ms: 50 },
      { step: "submit", ms: 30 },
      { step: "wait", ms: 900 },
      { step: "save", ms: 100 },
    ],
  });
});
