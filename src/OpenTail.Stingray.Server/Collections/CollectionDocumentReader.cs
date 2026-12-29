using System.IO.Compression;
using System.Text;
using System.Xml;
using System.Xml.Linq;
using OpenTail.Stingray.Server.Endpoints;
using UglyToad.PdfPig;
using UglyToad.PdfPig.DocumentLayoutAnalysis.TextExtractor;

namespace OpenTail.Stingray.Server.Collections;

/// <summary>Extracts uploaded documents into independently cited pages or sheets.</summary>
internal static class CollectionDocumentReader
{
    private const int MaxBytes = 16 * 1024 * 1024;
    private const long MaxExpandedBytes = 64L * 1024 * 1024;
    private static readonly XNamespace W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
    private static readonly XNamespace S = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
    private static readonly XNamespace R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
    private static readonly XNamespace P = "http://schemas.openxmlformats.org/package/2006/relationships";

    public static IReadOnlyList<CollectionDocumentInput?> Expand(CollectionDocumentInput? input)
    {
        if (input?.DataBase64 is null) return [input];
        if (input.Text is not null || string.IsNullOrWhiteSpace(input.Name))
            throw new InvalidDataException("An uploaded document needs a name and either text or data_base64.");
        if (input.DataBase64.Length > (MaxBytes + 2) / 3 * 4)
            throw new InvalidDataException("Document exceeds the 16 MiB upload limit.");
        byte[] bytes = Convert.FromBase64String(input.DataBase64);
        if (bytes.Length > MaxBytes) throw new InvalidDataException("Document exceeds the 16 MiB upload limit.");
        string name = input.Name;
        string ext = Path.GetExtension(name).ToLowerInvariant();
        try
        {
            if (ext == ".pdf")
            {
                using var pdf = PdfDocument.Open(bytes);
                if (pdf.NumberOfPages > 2000) throw new InvalidDataException("PDF exceeds 2000 pages.");
                return pdf.GetPages().Select(page => (CollectionDocumentInput?)new CollectionDocumentInput(
                    Citation(name, "page " + page.Number), ContentOrderTextExtractor.GetText(page)))
                    .Where(d => !string.IsNullOrWhiteSpace(d!.Text)).ToArray();
            }
            if (ext is not (".docx" or ".xlsx"))
                throw new NotSupportedException("Document uploads support PDF, DOCX and XLSX.");
            using var stream = new MemoryStream(bytes, writable: false);
            using var zip = new ZipArchive(stream, ZipArchiveMode.Read);
            if (zip.Entries.Count > 10000 || zip.Entries.Sum(e => e.Length) > MaxExpandedBytes)
                throw new InvalidDataException("Office document exceeds the expanded size limit.");
            return ext == ".docx" ? ReadWord(zip, name) : ReadWorkbook(zip, name);
        }
        catch (Exception ex) when (ex is not (InvalidDataException or NotSupportedException or FormatException))
        {
            throw new InvalidDataException("Unable to read document: " + ex.Message, ex);
        }
    }

    private static string Citation(string name, string location)
    {
        string suffix = " [" + new string(location.Where(c => !char.IsControl(c)).ToArray()) + "]";
        if (suffix.Length > 100) suffix = suffix[..99] + "]";
        return name[..Math.Min(name.Length, 256 - suffix.Length)] + suffix;
    }

    private static XDocument Xml(ZipArchive zip, string path)
    {
        var entry = zip.GetEntry(path) ?? throw new InvalidDataException("Missing Office part " + path);
        using var stream = entry.Open();
        using var reader = XmlReader.Create(stream, new XmlReaderSettings
        {
            DtdProcessing = DtdProcessing.Prohibit, XmlResolver = null, MaxCharactersInDocument = MaxExpandedBytes
        });
        return XDocument.Load(reader);
    }

    private static IReadOnlyList<CollectionDocumentInput?> ReadWord(ZipArchive zip, string name)
    {
        var doc = Xml(zip, "word/document.xml");
        List<string> pages = [];
        var text = new StringBuilder();
        foreach (var el in doc.Descendants())
        {
            if (el.Name == W + "t") text.Append(el.Value);
            else if (el.Name == W + "tab") text.Append('\t');
            else if (el.Name == W + "br")
            {
                if ((string?)el.Attribute(W + "type") == "page") { pages.Add(text.ToString()); text.Clear(); }
                else text.Append('\n');
            }
            else if (el.Name == W + "p") { if (text.Length > 0) text.Append('\n'); }
        }
        pages.Add(text.ToString());
        return pages.Select((p, i) => (CollectionDocumentInput?)new CollectionDocumentInput(Citation(name, "page " + (i + 1)), p))
            .Where(p => !string.IsNullOrWhiteSpace(p!.Text)).ToArray();
    }

    private static IReadOnlyList<CollectionDocumentInput?> ReadWorkbook(ZipArchive zip, string name)
    {
        var workbook = Xml(zip, "xl/workbook.xml");
        var rels = Xml(zip, "xl/_rels/workbook.xml.rels").Descendants(P + "Relationship")
            .Where(e => (string?)e.Attribute("TargetMode") != "External")
            .ToDictionary(e => (string?)e.Attribute("Id") ?? "", e => (string?)e.Attribute("Target") ?? "");
        string[] shared = zip.GetEntry("xl/sharedStrings.xml") is null ? [] :
            Xml(zip, "xl/sharedStrings.xml").Descendants(S + "si")
                .Select(si => string.Concat(si.Descendants(S + "t").Select(t => t.Value))).ToArray();
        List<CollectionDocumentInput?> result = [];
        foreach (var sheet in workbook.Descendants(S + "sheet"))
        {
            string id = (string?)sheet.Attribute(R + "id") ?? "";
            if (!rels.TryGetValue(id, out string? target)) throw new InvalidDataException("Missing worksheet relationship.");
            string path = target.StartsWith("/xl/", StringComparison.Ordinal) ? target[1..] : "xl/" + target;
            if (!path.StartsWith("xl/worksheets/", StringComparison.Ordinal) || path.Contains("..") || path.Contains('\\'))
                throw new InvalidDataException("Invalid worksheet path.");
            var xml = Xml(zip, path);
            var text = new StringBuilder();
            foreach (var row in xml.Descendants(S + "row"))
            {
                foreach (var cell in row.Elements(S + "c"))
                {
                    string? value = (string?)cell.Element(S + "v");
                    string? type = (string?)cell.Attribute("t");
                    if (type == "s" && value is not null)
                    {
                        if (!int.TryParse(value, out int i) || (uint)i >= (uint)shared.Length)
                            throw new InvalidDataException("Invalid shared string index.");
                        value = shared[i];
                    }
                    if (type == "inlineStr") value = string.Concat(cell.Descendants(S + "t").Select(t => t.Value));
                    if (!string.IsNullOrEmpty(value)) text.Append((string?)cell.Attribute("r") ?? "cell").Append('=').Append(value).Append('\t');
                }
                text.Append('\n');
            }
            if (!string.IsNullOrWhiteSpace(text.ToString()))
                result.Add(new CollectionDocumentInput(Citation(name, "sheet " + ((string?)sheet.Attribute("name") ?? id)), text.ToString()));
        }
        return result;
    }
}
