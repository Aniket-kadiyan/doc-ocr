import { afterEach, describe, expect, it, vi } from "vitest";
import { cadViewerDrawing, openableDrawing } from "@/lib/pdfLoader";

const dwg = () =>
  new File([new Uint8Array([...new TextEncoder().encode("AC1032"), 0, 0])], "layout.dwg");
const dxf = () => new File(["  0\nSECTION\n  2\nHEADER\n  0\nENDSEC\n"], "part.dxf");
const step = () => new File(["ISO-10303-21;\nHEADER;\n"], "enclosure.stp");

function stubFetch(response: Response) {
  const fetchMock = vi.fn<(input: RequestInfo | URL, init?: RequestInit) => Promise<Response>>(
    async () => response
  );
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("openableDrawing", () => {
  it("keeps DWG and DXF as they are for the CAD viewer", async () => {
    const fetchMock = stubFetch(new Response(null, { status: 500 }));
    const drawing = dwg();
    const part = dxf();

    expect(await openableDrawing(drawing, true)).toBe(drawing);
    expect(await openableDrawing(part, true)).toBe(part);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it.each([dwg, dxf])("opens standard DWG and DXF imports as PDFs", async (drawing) => {
    const source = drawing();
    const fetchMock = stubFetch(new Response("%PDF-1.7"));
    const opened = await openableDrawing(source);
    expect(String(fetchMock.mock.calls[0][0])).toMatch(/\/documents\/cad-to-pdf$/);
    expect(opened.name).toBe(source.name.replace(/\.[^.]+$/, ".pdf"));
  });

  it("still converts a STEP model to a PDF of drawn views", async () => {
    const fetchMock = stubFetch(
      new Response("%PDF-1.7", { status: 200, headers: { "Content-Type": "application/pdf" } })
    );

    const opened = await openableDrawing(step());

    expect(String(fetchMock.mock.calls[0][0])).toMatch(/\/documents\/cad-to-pdf$/);
    expect(opened.name).toBe("enclosure.pdf");
    expect(opened.type).toBe("application/pdf");
  });
});

describe("cadViewerDrawing", () => {
  it("returns the converted DXF and the area its content sits in", async () => {
    const fetchMock = stubFetch(
      new Response("  0\nEOF\n", {
        status: 200,
        headers: { "X-Cad-Content-Bounds": "-1.5,2,300,400.25", "X-Cad-Text-Height": "17.5" },
      })
    );

    const { dxf: converted, contentBounds, textHeight } = await cadViewerDrawing(dwg());

    expect(String(fetchMock.mock.calls[0][0])).toMatch(/\/documents\/cad-to-dxf$/);
    expect(await converted.text()).toBe("  0\nEOF\n");
    expect(contentBounds).toEqual({ minX: -1.5, minY: 2, maxX: 300, maxY: 400.25 });
    expect(textHeight).toBe(17.5);
  });

  it("fits the whole drawing when the bounds are missing or malformed", async () => {
    stubFetch(new Response("dxf", { status: 200 }));
    const bare = await cadViewerDrawing(dxf());
    expect(bare.contentBounds).toBeNull();
    expect(bare.textHeight).toBeNull();

    stubFetch(new Response("dxf", { status: 200, headers: { "X-Cad-Content-Bounds": "1,2,x,4" } }));
    expect((await cadViewerDrawing(dxf())).contentBounds).toBeNull();
  });

  it("reports the backend's reason when the drawing cannot be converted", async () => {
    stubFetch(
      new Response(JSON.stringify({ detail: "Could not convert the DWG file: bad header" }), {
        status: 422,
        headers: { "Content-Type": "application/json" },
      })
    );

    await expect(cadViewerDrawing(dwg())).rejects.toThrow("bad header");
  });
});
