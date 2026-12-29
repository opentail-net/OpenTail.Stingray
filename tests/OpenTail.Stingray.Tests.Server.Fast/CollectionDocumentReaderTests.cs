using System.IO.Compression;
using System.Text;
using OpenTail.Stingray.Server.Collections;
using OpenTail.Stingray.Server.Endpoints;

namespace OpenTail.Stingray.Tests.Server.Fast;

public sealed class CollectionDocumentReaderTests
{
    private static string Zip(params (string Path, string Text)[] entries)
    {
        using var memory = new MemoryStream();
        using (var zip = new ZipArchive(memory, ZipArchiveMode.Create, true))
            foreach (var (path, text) in entries)
            {
                using var writer = new StreamWriter(zip.CreateEntry(path).Open(), Encoding.UTF8);
                writer.Write(text);
            }
        return Convert.ToBase64String(memory.ToArray());
    }

    [Fact]
    public void Pdf_CitesPhysicalPages()
    {
        string[] objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 6 0 R >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 7 0 R >>",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            null!, null!
        ];
        for (int i = 5; i < 7; i++)
        {
            string content = "BT /F1 12 Tf 20 700 Td (" + (i == 5 ? "First page" : "Second page") + ") Tj ET";
            objects[i] = "<< /Length " + content.Length + " >>\nstream\n" + content + "\nendstream";
        }
        var pdf = new StringBuilder("%PDF-1.4\n");
        List<int> offsets = [0];
        for (int i = 0; i < objects.Length; i++)
        {
            offsets.Add(pdf.Length);
            pdf.Append(i + 1).Append(" 0 obj\n").Append(objects[i]).Append("\nendobj\n");
        }
        int xref = pdf.Length;
        pdf.Append("xref\n0 8\n0000000000 65535 f \n");
        foreach (int offset in offsets.Skip(1)) pdf.Append(offset.ToString("D10")).Append(" 00000 n \n");
        pdf.Append("trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n").Append(xref).Append("\n%%EOF");
        var pages = CollectionDocumentReader.Expand(new CollectionDocumentInput("report.pdf", null,
            Convert.ToBase64String(Encoding.ASCII.GetBytes(pdf.ToString()))));
        Assert.Equal("report.pdf [page 1]", pages[0]!.Name);
        Assert.Contains("Second page", pages[1]!.Text);
    }

    [Fact]
    public void Word_CitesExplicitPageBreaks()
    {
        string data = Zip(("word/document.xml", """
            <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>
            <w:p><w:r><w:t>First</w:t><w:br w:type="page"/><w:t>Second</w:t></w:r></w:p>
            </w:body></w:document>
            """));
        var pages = CollectionDocumentReader.Expand(new CollectionDocumentInput("report.docx", null, data));
        Assert.Equal("report.docx [page 2]", pages[1]!.Name);
        Assert.Equal("Second", pages[1]!.Text);
    }

    [Fact]
    public void Workbook_CitesSheetAndResolvesSharedStrings()
    {
        string data = Zip(
            ("xl/workbook.xml", """
            <workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Sales" r:id="rId1"/></sheets></workbook>
            """),
            ("xl/_rels/workbook.xml.rels", """
            <Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>
            """),
            ("xl/sharedStrings.xml", """
            <sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><si><t>Revenue</t></si></sst>
            """),
            ("xl/worksheets/sheet1.xml", """
            <worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row><c r="A1" t="s"><v>0</v></c><c r="B1"><v>42</v></c></row></sheetData></worksheet>
            """));
        var sheet = Assert.Single(CollectionDocumentReader.Expand(new CollectionDocumentInput("data.xlsx", null, data)));
        Assert.Equal("data.xlsx [sheet Sales]", sheet!.Name);
        Assert.Contains("A1=Revenue", sheet.Text);
        Assert.Contains("B1=42", sheet.Text);
    }

    [Fact]
    public void Word_RejectsExternalEntities()
    {
        string data = Zip(("word/document.xml", "<!DOCTYPE x [<!ENTITY e SYSTEM 'file:///secret'>]><x>&e;</x>"));
        Assert.Throws<InvalidDataException>(() => CollectionDocumentReader.Expand(new CollectionDocumentInput("x.docx", null, data)));
    }
}
