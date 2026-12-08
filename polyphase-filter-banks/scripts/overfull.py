import re
log = open('polyphase_notes.log', encoding='latin-1').read()
cur = 'main'
for m in re.finditer(r'\(\./([\w\-/]+\.tex)|Overfull \\hbox \(([\d.]+)pt too wide\) (?:in paragraph at lines (\d+)--(\d+)|detected at line (\d+))', log):
    if m.group(1):
        cur = m.group(1)
    else:
        w = float(m.group(2))
        if w > 3:
            print(f"{cur}: {w:.0f}pt line {m.group(3) or m.group(5)}")
