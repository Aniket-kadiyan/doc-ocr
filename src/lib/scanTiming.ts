import { getOcrApiUrl } from "@/lib/paddleOcrClient";
import { fetchWithRequestId } from "@/lib/requestDiagnostics";

type ScanStep =
  | "prepare"
  | "render"
  | "encode"
  | "submit"
  | "wait"
  | "apply"
  | "title"
  | "save";

type ScanTimingStatus = "succeeded" | "failed" | "cancelled";

/** One clock for a whole-page scan or a queue of selected sections. */
export class ScanTiming {
  private readonly started = performance.now();
  private readonly steps: Array<{ step: ScanStep; ms: number }> = [];
  private readonly jobIds: string[] = [];
  private current: ScanStep = "prepare";
  private offset = 0;
  private balloons = 0;
  private finished = false;

  constructor(private readonly scope: "page" | "sections") {}

  private closeStep(): void {
    const end = Math.round(performance.now() - this.started);
    if (end > this.offset) {
      const previous = this.steps.at(-1);
      const ms = end - this.offset;
      if (previous?.step === this.current) previous.ms += ms;
      else this.steps.push({ step: this.current, ms });
    }
    this.offset = end;
  }

  step(next: ScanStep): void {
    if (this.finished || this.current === next) return;
    this.closeStep();
    this.current = next;
  }

  job(id: string): void {
    this.jobIds.push(id);
  }

  get lastJobId(): string | undefined {
    return this.jobIds.at(-1);
  }

  added(count: number): void {
    this.balloons += count;
  }

  finish(status: ScanTimingStatus): void {
    if (this.finished) return;
    this.closeStep();
    this.finished = true;
    void fetchWithRequestId(
      `${getOcrApiUrl()}/ocr/scan-timing`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scope: this.scope,
          status,
          balloons: this.balloons,
          steps: this.steps,
          job_ids: this.jobIds,
        }),
      },
      { operation: "scan.timing", notifyAuthenticationRequired: false }
    ).catch(() => {
      // A diagnostic transport failure must not interrupt the drawing workflow.
    });
  }
}
