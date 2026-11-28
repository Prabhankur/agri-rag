"""SYNTHETIC test documents.

These texts are invented for software testing only. Product names ("Examplocide",
"Sampleazole") are fictional and all numbers are arbitrary. They are NOT agricultural advice and
must never be ingested into a production knowledge base.
"""

from __future__ import annotations

import io

ADVISORY_MD = """# Rice crop advisory (SYNTHETIC TEST FIXTURE)

## Nursery preparation
Prepare raised nursery beds with good drainage. Mix well decomposed farmyard manure into the soil
before sowing. Keep the beds moist but not waterlogged during the first two weeks.

## Stem borer management
For control of yellow stem borer in rice:
- Spray Examplocide 20% SC @ 1.5 ml per litre of water at the tillering stage.
- Repeat the spray after 15 days if dead hearts exceed the threshold.
Precautions: wear gloves and a mask while spraying. Waiting period: 21 days before harvest.

## Blast management
Spray Sampleazole 75% WP @ 0.6 g per litre of water at the first appearance of rice blast lesions.
Do not spray during rain.

## Harvesting
Harvest when most grains in the panicle turn golden yellow. Dry the grain to safe moisture before storage.
"""

ADVISORY_HTML = """<!doctype html><html><head><title>Wheat advisory (SYNTHETIC)</title>
<meta name="description" content="synthetic test page"></head>
<body><nav>Home | About | Contact</nav>
<main>
<h1>Wheat rabi advisory for Punjab (SYNTHETIC TEST FIXTURE)</h1>
<h2>Yellow rust</h2>
<p>Monitor wheat fields in Punjab for yellow rust stripes on leaves during cool humid weather.</p>
<p>Spray Sampleazole 25% EC @ 1 ml per litre of water when the first stripes are seen.</p>
<h2>Irrigation</h2>
<p>Give the first irrigation at crown root initiation stage of wheat.</p>
<table><tr><th>Stage</th><th>Days after sowing</th></tr>
<tr><td>Crown root initiation</td><td>20-25</td></tr>
<tr><td>Tillering</td><td>40-45</td></tr></table>
</main><footer>Copyright footer text</footer></body></html>
"""

REGISTRATION_CSV = """Name of the Insecticide,Crop,Common name of pest,Dosage/ha a.i. (g),Formulation (g/ml),Waiting period (days)
Examplocide 20% SC,Rice,Yellow stem borer,30,150,21
Examplocide 20% SC,Cotton,Pink bollworm,40,200,30
Sampleazole 75% WP,Rice,Blast,225,300,14
"""

HINDI_MD = """# धान की खेती (SYNTHETIC TEST FIXTURE)

## तना छेदक
धान में तना छेदक के नियंत्रण के लिए Examplocide 20% SC की 1.5 मि.ली. प्रति लीटर पानी में घोलकर छिड़काव करें।
छिड़काव के समय दस्ताने और मास्क पहनें।
"""


def make_pdf_bytes() -> bytes:
    """Build a small PDF with a heading, paragraphs and a dosage table (requires reportlab)."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, title="Maize pest guide (SYNTHETIC)")
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Maize pest guide (SYNTHETIC TEST FIXTURE)", styles["Title"]),
        Paragraph("Fall armyworm", styles["Heading2"]),
        Paragraph(
            "Fall armyworm larvae feed inside the whorl of maize plants. Scout fields twice a week "
            "and look for window-pane feeding on young leaves. " * 3,
            styles["BodyText"],
        ),
        Spacer(1, 12),
        Table(
            [["Product", "Dose", "Waiting period"],
             ["Examplocide 20% SC", "0.4 ml per litre of water", "21 days"]],
            style=TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black)]),
        ),
        Paragraph("Harvest", styles["Heading2"]),
        Paragraph("Harvest cobs when husks turn dry and brown. " * 4, styles["BodyText"]),
    ]
    doc.build(story)
    return buf.getvalue()
