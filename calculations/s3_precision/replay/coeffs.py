from decimal import Decimal, localcontext
from pathlib import Path
import math,struct
D=Decimal
with localcontext() as c, open('coeffs.bin','wb') as f:
    c.prec=100
    def write(v):
        hi=float(v)
        lo=float(v-D.from_float(hi))
        f.write(struct.pack('<dd',hi,lo))
    for i in range(25):
        write(D(1)/D(math.factorial(i)))
    for line in Path('data/plan.tsv').read_text(encoding='utf8').splitlines():
        name,rel,n,k=line.split('\t')
        for temp in Path('data/temps.txt').read_text().splitlines():
            y=D(1)/(D(temp)*D(k))
            write(-D(1)/(y.exp()-(-y).exp()))
