import re, sys
logname = sys.argv[1] if len(sys.argv) > 1 else 'anomaly_detection.log'
log = open(logname, encoding='latin-1').read()
cur = 'main'
n = 0
for m in re.finditer(r'\(\./([\w\-/]+\.tex)|Overfull \\hbox \(([\d.]+)pt too wide\) (?:in paragraph at lines (\d+)--(\d+)|detected at line (\d+))', log):
    if m.group(1):
        cur = m.group(1)
    else:
        w = float(m.group(2))
        if w > 3:
            n += 1
            print(f"{cur}: {w:.0f}pt line {m.group(3) or m.group(5)}")
print(f'{n} overfull boxes wider than 3pt')
