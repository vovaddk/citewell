"""Write the DOCX and PDF samples. The Markdown and HTML ones are edited by hand.

    uv run python evals/make_samples.py

The output is byte-for-byte reproducible. The PDF is in English because the fonts built into
PDF have no Cyrillic letters, and this repository ships no font files.
"""

import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import A4  # pyright: ignore[reportMissingTypeStubs]
from reportlab.lib.styles import (  # pyright: ignore[reportMissingTypeStubs]
    ParagraphStyle,
    getSampleStyleSheet,
)
from reportlab.platypus import (  # pyright: ignore[reportMissingTypeStubs]
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
)

SAMPLES = Path(__file__).parent.parent / "samples"

SECURITY = """\
# Information security policy
It covers all laptops, phones and cloud accounts used for work at Norvane.
## Passwords and sign-in
Passwords have at least 14 characters and are kept in the company password manager. Every \
account that supports it uses a hardware security key; codes sent by SMS are not allowed as a \
second factor.
## Lost or stolen devices
Report a lost laptop or phone to security@norvane.example within one hour, at any time of day. \
The device is then locked and wiped remotely. Nobody is punished for reporting quickly.
## Data classes
| Class | Examples | Where it may be stored |
| Public | website, press releases | anywhere |
| Internal | plans, meeting notes | company cloud only |
| Confidential | customer readings, salaries, contracts | encrypted folders with named access |
## Access reviews
Team leads review who has access to their systems every quarter. Access that was not used for 90 \
days is removed. People who leave the company lose all access on their last working day by 18:00.
## Software on laptops
You may install software from the approved catalogue yourself. Anything else needs a request; \
the security team answers within two working days. Browser extensions that read page content are \
not allowed.
## Backups
Customer data is backed up every six hours to a second region and kept for 35 days. A full \
restore is rehearsed twice a year; the last rehearsal took 3 hours and 10 minutes.
## Suspicious messages
Forward a suspicious e-mail with the button "Report phishing" and do not reply to it. The finance \
team never changes bank details because of an e-mail alone: it calls the supplier back on a \
known number.
"""

SUPPORT = """\
# Регламент підтримки клієнтів
Документ описує, як команда підтримки «Норвейн» працює зі зверненнями.
## Години роботи
Підтримка відповідає щодня з 8:00 до 22:00 за київським часом. Уночі працює лише автоматична \
сторінка стану сервісу.
## Час першої відповіді
| Тариф | Чат | Електронна пошта |
| Базовий | до 2 годин | до 24 годин |
| Бізнес | до 15 хвилин | до 4 годин |
| Корпоративний | до 5 хвилин | до 1 години |
## Компенсація за простій
Якщо сервіс був недоступний понад 4 години на місяць, клієнт отримує знижку 10% від місячного \
платежу. За простій понад 24 години знижка становить 50%. Клієнт має звернутися по неї протягом \
30 днів.
## Повернення грошей за підписку
Річну підписку можна скасувати протягом 14 днів із повним поверненням коштів. Пізніше повертаємо \
гроші лише за повні невикористані місяці. Рішення про суми понад 20 000 грн ухвалює керівниця \
підтримки.
## Ескалація
Якщо звернення не вирішене за 3 робочі дні, його передають другій лінії. Погрози, витік даних і \
запити від журналістів одразу передають керівниці підтримки.
## Тон спілкування
Пишемо мовою клієнта, звертаємося на «ви», не використовуємо внутрішніх назв і кодів помилок. \
Вибачаємося один раз і одразу кажемо, що робимо далі.
## Видалення даних клієнта
Запит на видалення облікового запису виконуємо протягом 30 днів. Рахунки зберігаємо 3 роки, бо \
цього вимагає закон. Перед видаленням підтверджуємо особу листом на зареєстровану адресу.
"""

MANUAL = """\
# Aira 2 sensor: user manual
Aira 2 measures carbon dioxide, fine dust, temperature and humidity indoors.
## Placing the sensor
Mount the sensor 1.2 to 1.6 metres above the floor, at least one metre away from windows, doors \
and radiators. Do not cover the slots on the sides. One sensor covers a room of up to 60 square \
metres.
## First start
Hold the button for three seconds until the ring turns white. Open the Aira app, choose Add \
sensor and scan the code on the back. The sensor connects to 2.4 GHz wireless networks only. The \
first readings are stable after 20 minutes.
## Light ring colours
Green means that carbon dioxide is below 800 ppm. Yellow means 800 to 1,400 ppm: open a window \
soon. Red means more than 1,400 ppm: air the room now. A slowly blinking blue ring means that the \
sensor has lost its network connection.
# Care and maintenance
## Calibration
The carbon dioxide sensor calibrates itself once a week if the room is aired regularly. To \
calibrate it by hand, place it outdoors in the shade for 30 minutes and press the button five \
times. Repeat this once a year.
## Cleaning
Wipe the case with a dry cloth every month. Never use alcohol, sprays or compressed air: they \
damage the dust sensor permanently.
## Battery
The built-in battery lasts for about 9 days without mains power. Charge it with the supplied 5 V \
adapter; a full charge takes 3 hours. Below 10% the sensor measures every 15 minutes instead of \
every minute.
# Troubleshooting
## Error codes
E07 means that the fan is blocked: clean the slots with a soft brush. E12 means that the dust \
sensor has reached the end of its life and must be replaced by the service centre. E31 means that \
the memory is full because the sensor has been offline for more than 40 days.
## Factory reset
Press and hold the button for 15 seconds until the ring blinks red three times. All settings and \
stored readings on the device are erased. Readings that were already sent to the cloud remain.
# Technical data
## Measuring range and accuracy
Carbon dioxide: 400 to 5,000 ppm, accuracy plus or minus 40 ppm. Temperature: 0 to 50 degrees \
Celsius, accuracy plus or minus 0.3 degrees. Humidity: 0 to 95 percent, accuracy plus or minus 3 \
percent.
## Operating conditions
Use the sensor indoors only, between 0 and 45 degrees Celsius. It is not waterproof, and it is \
not a safety device: it does not detect smoke, natural gas or carbon monoxide.
"""

_W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
_XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
_TYPES = (
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" '
    'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-'
    'officedocument.wordprocessingml.document.main+xml"/>'
    '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-'
    'officedocument.wordprocessingml.styles+xml"/></Types>'
)
_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_RELS = '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{}'
_ROOT_RELS = _RELS.format(
    f'<Relationship Id="r1" Type="{_REL}/officeDocument" Target="word/document.xml"/>'
    "</Relationships>"
)
_DOCUMENT_RELS = _RELS.format(
    f'<Relationship Id="r1" Type="{_REL}/styles" Target="styles.xml"/></Relationships>'
)


def _style(level: int) -> str:
    return (
        f'<w:style w:type="paragraph" w:styleId="H{level}"><w:name w:val="heading {level}"/>'
        f'<w:pPr><w:outlineLvl w:val="{level - 1}"/></w:pPr>'
        f'<w:rPr><w:b/><w:sz w:val="{40 - 8 * level}"/></w:rPr></w:style>'
    )


def _paragraph(text: str, style: str = "") -> str:
    properties = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f'<w:p>{properties}<w:r><w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'


def write_docx(path: Path, source: str) -> None:
    body: list[str] = []
    rows: list[str] = []
    for line in [*source.splitlines(), ""]:
        if line.startswith("|"):
            cells = (_paragraph(cell.strip()) for cell in line.strip("|").split("|"))
            rows.append("<w:tr>" + "".join(f"<w:tc>{cell}</w:tc>" for cell in cells) + "</w:tr>")
            continue
        if rows:
            body.append(f"<w:tbl>{''.join(rows)}</w:tbl>")
            rows = []
        if line.startswith("#"):
            marks, _, title = line.partition(" ")
            body.append(_paragraph(title, f"H{len(marks)}"))
        elif line:
            body.append(_paragraph(line))
    members = {
        "[Content_Types].xml": _TYPES,
        "_rels/.rels": _ROOT_RELS,
        "word/_rels/document.xml.rels": _DOCUMENT_RELS,
        "word/styles.xml": f"<w:styles {_W}>{_style(1)}{_style(2)}</w:styles>",
        "word/document.xml": f"<w:document {_W}><w:body>{''.join(body)}</w:body></w:document>",
    }
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in members.items():
            archive.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), _XML + content)


def write_pdf(path: Path, source: str) -> None:
    sheet = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=sheet["BodyText"], fontSize=11, leading=15, spaceAfter=8)
    story: list[object] = []
    for line in source.splitlines():
        if line.startswith("# "):
            if story:
                story.append(PageBreak())
            story.append(Paragraph(escape(line[2:]), sheet["Heading1"]))
        elif line.startswith("## "):
            story.append(Paragraph(escape(line[3:]), sheet["Heading2"]))
        else:
            story.append(Paragraph(escape(line), body))

    def footer(canvas: object, document: object) -> None:
        canvas.setFont("Helvetica", 8)  # pyright: ignore
        canvas.drawString(72, 40, f"Norvane, Aira 2 user manual, page {document.page}")  # pyright: ignore

    template = SimpleDocTemplate(str(path), pagesize=A4, title="Aira 2 user manual", invariant=1)
    template.build(story, onFirstPage=footer, onLaterPages=footer)  # pyright: ignore


if __name__ == "__main__":
    write_docx(SAMPLES / "security-policy.docx", SECURITY)
    write_docx(SAMPLES / "регламент-підтримки.docx", SUPPORT)
    write_pdf(SAMPLES / "aira-2-manual.pdf", MANUAL)
