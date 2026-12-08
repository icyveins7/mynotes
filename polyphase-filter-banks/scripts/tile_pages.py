import sys, glob
from PIL import Image
files = sorted(glob.glob(sys.argv[1] + '-*.png'))
per = int(sys.argv[2]) if len(sys.argv) > 2 else 6
for gi in range(0, len(files), per):
    ims = [Image.open(f) for f in files[gi:gi+per]]
    w, h = ims[0].size
    cols = 3
    rows = (len(ims) + cols - 1) // cols
    out = Image.new('RGB', (w * cols, h * rows), 'white')
    for i, im in enumerate(ims):
        out.paste(im, ((i % cols) * w, (i // cols) * h))
    out.save(f"{sys.argv[1]}_tile{gi//per:02d}.png")
