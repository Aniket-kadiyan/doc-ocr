// Web worker that parses DXF and builds the CAD viewer's scene off the main
// thread; a large site plan takes seconds and would freeze the page.
import { DxfViewer } from "dxf-viewer";

DxfViewer.SetupWorker();
