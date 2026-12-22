"""Generate the technical report from memoria.md. Run from repository root."""
from html import escape
from pathlib import Path
import re
import sys

from PyQt5.QtCore import QRectF, Qt
from PyQt5.QtGui import QFont, QPainter, QPdfWriter, QTextDocument, QColor, QPageSize
from PyQt5.QtWidgets import QApplication

from src import __author__, __version__


def chapter(text):
    body = []
    table = False
    code = False
    for raw in text.splitlines():
        if table and not raw.startswith('|'):
            body.append('</table>')
            table = False
        if raw.startswith('```'):
            code = not code
            body.append('<pre>' if code else '</pre>')
        elif code:
            body.append(escape(raw)+'\n')
        elif raw.startswith('!['):
            alt, name = re.fullmatch(r'!\[(.*)\]\((.*)\)', raw).groups()
            path = Path(__file__).parent/name
            body.append(f'<p align="center"><img width="600" src="{path.resolve()}"><br>{escape(alt)}</p>')
        elif raw.startswith('|'):
            if raw.startswith('|---'):
                continue
            tag = 'td' if table else 'th'
            if not table:
                body.append('<table cellspacing="2" cellpadding="6">')
                table = True
            cells = ''.join(f'<{tag}>{escape(s.strip())}</{tag}>' for s in raw.strip('|').split('|'))
            body.append('<tr>'+cells+'</tr>')
        elif raw:
            line = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', escape(raw))
            line = re.sub(r'`(.*?)`', r'<code>\1</code>', line)
            line = re.sub(r'\[(.*?)\]\((.*?)\)', r'\1 (\2)', line)
            body.append('<h1>'+line[2:]+'</h1>' if line.startswith('# ') else '<p>'+line+'</p>')
    return ''.join(body)


def main(output):
    app = QApplication([])
    pdf = QPdfWriter(str(output))
    pdf.setTitle('PyRoddier · Memoria técnica · '+__author__)
    pdf.setCreator(__author__)
    pdf.setResolution(120)
    pdf.setPageSize(QPageSize(QPageSize.A4))
    painter = QPainter(pdf)
    width, height = pdf.width()-104, pdf.height()-162
    source = Path(__file__).with_name('memoria.md').read_text(encoding='utf-8')
    for number, content in enumerate(source.split('\n## ')):
        if number:
            pdf.newPage()
            title, text = content.split('\n', 1)
            content = '# '+title+'\n'+text
        doc = QTextDocument()
        doc.setDefaultStyleSheet('body{font-family:DejaVu Sans;color:#172e42}h1{font-size:23px;color:#09685f} '
                                 'p{margin-top:11px;line-height:125%} th{color:white;background:#19435b}'
                                 'td{background:#e8f4f3} code,pre{color:#056052;font-size:13px}')
        doc.setTextWidth(width)
        doc.setHtml('<body>'+chapter(content)+'</body>')
        for size in range(19, 12, -1):
            font = QFont('DejaVu Sans')
            font.setPixelSize(size)
            doc.setDefaultFont(font)
            if doc.size().height() <= height and doc.idealWidth() <= width+1:
                break
        else:
            raise ValueError(f'La sección {number} excede la página')
        painter.setPen(QColor('#0b7169'))
        painter.setFont(QFont('DejaVu Sans', 9))
        painter.drawText(52, 40, 'PYRODDIER     /     '+__version__+'      •      MEMORIA TÉCNICA')
        painter.drawLine(52, 58, width+52, 58)
        painter.save()
        painter.translate(52, 79)
        doc.drawContents(painter)
        painter.restore()
        painter.drawText(52, pdf.height()-34, __author__)
        painter.drawText(QRectF(52, pdf.height()-55, width, 35), Qt.AlignRight, str(number+1))
    painter.end()
    app.quit()


if __name__ == '__main__':
    main(Path(sys.argv[1]))
