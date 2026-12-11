// Converts a DWG (or DXF) drawing to ASCII DXF for backend/cad_documents.py.
//
// DWG is a closed binary format and Python has no permissively licensed
// reader that keeps a drawing intact, so this small tool uses ACadSharp (MIT)
// to read it and write DXF, which ezdxf then draws to PDF and the browser's
// CAD viewer draws directly. Model space, every paper-space layout and their
// viewports are carried over unchanged.
//
// Usage: dwg2dxf-acadsharp <input.dwg|input.dxf> <output.dxf>
// Exit codes: 0 converted, 1 the drawing could not be read or written, 2 usage.

using ACadSharp;
using ACadSharp.Entities;
using ACadSharp.IO;

if (args.Length != 2)
{
    Console.Error.WriteLine("usage: dwg2dxf-acadsharp <input.dwg|input.dxf> <output.dxf>");
    return 2;
}

var (input, output) = (args[0], args[1]);
var warnings = 0;

void Notify(object? sender, NotificationEventArgs e)
{
    // Unsupported objects are reported per entity; the totals are enough.
    if (e.NotificationType is NotificationType.Error or NotificationType.Warning)
    {
        warnings++;
    }
}

int coarsened;
try
{
    CadDocument doc;
    if (Path.GetExtension(input).Equals(".dxf", StringComparison.OrdinalIgnoreCase))
    {
        doc = DxfReader.Read(input, Notify);
    }
    else
    {
        // Failsafe skips objects it cannot decode instead of rejecting the file.
        doc = DwgReader.Read(input, new DwgReaderConfiguration { Failsafe = true }, Notify);
    }
    // DXF before AutoCAD 2007 is written in the drawing's ANSI code page, so
    // "°" or "Ö" turn into "?" in readers that expect UTF-8 (browsers do).
    // From 2007 on DXF is always UTF-8.
    if (doc.Header.Version < ACadVersion.AC1032)
    {
        doc.Header.Version = ACadVersion.AC1032;
    }
    coarsened = CoarsenDensePatterns(doc);
    DxfWriter.Write(output, doc, false, new DxfWriterConfiguration(), Notify);
    if (ContentBounds(doc) is { } bounds)
    {
        // Read by the backend; the CAD viewer opens on this area.
        Console.WriteLine($"content-bounds {bounds.MinX:R} {bounds.MinY:R} {bounds.MaxX:R} {bounds.MaxY:R}");
    }
    if (TypicalTextHeight(doc) is { } textHeight)
    {
        // Read by the backend; scans render the drawing so this text is legible.
        Console.WriteLine($"text-height {textHeight:R}");
    }
}
catch (Exception error)
{
    Console.Error.WriteLine($"{error.GetType().Name}: {error.Message}");
    return 1;
}

if (coarsened > 0)
{
    Console.Error.WriteLine($"coarsened {coarsened} dense hatch patterns");
}
if (warnings > 0)
{
    Console.Error.WriteLine($"converted with {warnings} warnings");
}
return 0;

// Viewers draw a pattern hatch dash by dash. A pattern laid over a whole site
// plan at its drawing scale asks for tens of millions of dashes (one factory
// layout had hatches needing 69 million) and crashes the viewer, so such a
// pattern is widened until it fits. Part-drawing hatches need a few thousand
// at most and are left alone.
static int CoarsenDensePatterns(CadDocument doc)
{
    const double MaxSegments = 20_000;
    var count = 0;
    foreach (var record in doc.BlockRecords)
    {
        foreach (var hatch in record.Entities.OfType<Hatch>())
        {
            if (hatch.IsSolid || hatch.Pattern is null || hatch.Pattern.Lines.Count == 0)
            {
                continue;
            }
            double span;
            try
            {
                var box = hatch.GetBoundingBox();
                span = Math.Sqrt(box.LengthX * box.LengthX + box.LengthY * box.LengthY);
            }
            catch (Exception)
            {
                continue; // a boundary ACadSharp cannot bound is drawn as it is
            }
            var scale = 1.0;
            while (PatternSegments(hatch.Pattern, span, scale) > MaxSegments)
            {
                scale *= 2;
            }
            if (scale == 1.0)
            {
                continue;
            }
            foreach (var line in hatch.Pattern.Lines)
            {
                line.Offset *= scale;
                for (var i = 0; i < line.DashLengths.Count; i++)
                {
                    line.DashLengths[i] *= scale;
                }
            }
            hatch.PatternScale *= scale;
            count++;
        }
    }
    return count;
}

// The model-space area worth opening a viewer on. Layouts often carry a few
// stray objects millions of units away (one factory plan spanned 23 km for a
// 200 m site), so fitting everything shows the drawing as a speck. The core
// of the drawing is where 98% of the entities sit; anything within half its
// size around it, like a sheet frame, still belongs to it.
static (double MinX, double MinY, double MaxX, double MaxY)? ContentBounds(CadDocument doc)
{
    var xs = new List<double>();
    var ys = new List<double>();
    void Add(double x, double y)
    {
        if (double.IsFinite(x) && double.IsFinite(y))
        {
            xs.Add(x);
            ys.Add(y);
        }
    }
    foreach (var entity in doc.ModelSpace.Entities)
    {
        if (entity is Insert insert)
        {
            // A block's own extent is costly to expand; its position is enough here.
            Add(insert.InsertPoint.X, insert.InsertPoint.Y);
            continue;
        }
        try
        {
            var box = entity.GetBoundingBox();
            Add(box.Min.X, box.Min.Y);
            Add(box.Max.X, box.Max.Y);
        }
        catch (Exception)
        {
            // an entity ACadSharp cannot bound does not move the view
        }
    }
    if (xs.Count == 0)
    {
        return null;
    }
    var sortedX = xs.Order().ToArray();
    var sortedY = ys.Order().ToArray();
    var low = sortedX.Length / 100;
    var high = sortedX.Length - 1 - low;
    var (coreMinX, coreMaxX) = (sortedX[low], sortedX[high]);
    var (coreMinY, coreMaxY) = (sortedY[low], sortedY[high]);
    var margin = Math.Max(Math.Max(coreMaxX - coreMinX, coreMaxY - coreMinY) / 2, 1e-6);
    double minX = double.MaxValue, minY = double.MaxValue, maxX = double.MinValue, maxY = double.MinValue;
    for (var i = 0; i < xs.Count; i++)
    {
        if (xs[i] < coreMinX - margin || xs[i] > coreMaxX + margin
            || ys[i] < coreMinY - margin || ys[i] > coreMaxY + margin)
        {
            continue;
        }
        (minX, maxX) = (Math.Min(minX, xs[i]), Math.Max(maxX, xs[i]));
        (minY, maxY) = (Math.Min(minY, ys[i]), Math.Max(maxY, ys[i]));
    }
    return (minX, minY, maxX, maxY);
}

// The usual height of model-space text, in drawing units: dimension text when
// the drawing has dimensions (those are what a scan reads), any text otherwise.
static double? TypicalTextHeight(CadDocument doc)
{
    var dimensions = new List<double>();
    var texts = new List<double>();
    foreach (var entity in doc.ModelSpace.Entities)
    {
        switch (entity)
        {
            case Dimension { Style: { } style }:
                dimensions.Add(style.TextHeight * (style.ScaleFactor > 0 ? style.ScaleFactor : 1));
                break;
            case TextEntity text:
                texts.Add(text.Height);
                break;
            case MText text:
                texts.Add(text.Height);
                break;
        }
    }
    var heights = dimensions.Where(h => h > 0 && double.IsFinite(h)).ToList();
    if (heights.Count == 0)
    {
        heights = texts.Where(h => h > 0 && double.IsFinite(h)).ToList();
    }
    if (heights.Count == 0)
    {
        return null;
    }
    heights.Sort();
    return heights[heights.Count / 2];
}

// Dashes needed to cover a boundary of the given diagonal with the pattern
// stretched by `scale`: parallel lines one offset apart, each cut into dashes
// one dash period long.
static double PatternSegments(HatchPattern pattern, double span, double scale)
{
    var total = 0.0;
    foreach (var line in pattern.Lines)
    {
        var spacing = Math.Abs(line.LineOffset) * scale;
        var lines = spacing > 1e-12 ? span / spacing : 1;
        var period = line.DashLengths.Sum(Math.Abs) * scale;
        total += lines * (period > 1e-12 ? span / period : 1);
    }
    return total;
}
