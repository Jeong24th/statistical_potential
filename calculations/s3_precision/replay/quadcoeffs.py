from decimal import Decimal, localcontext
from pathlib import Path
import math,struct
D=Decimal
with localcontext() as c, open('quadcoeffs.bin','wb') as f:
    c.prec=100
    def write(v):
        hi=float(v)
        lo=float(v-D.from_float(hi))
        r=v-D.from_float(hi)-D.from_float(lo)
        third=float(r)
        fourth=float(r-D.from_float(third))
        f.write(struct.pack('<dddd',hi,lo,third,fourth))
    write(D(2).ln())
    for i in range(41):
        write(D(1)/D(math.factorial(i)))
    for line in Path('data/plan.tsv').read_text(encoding='utf8').splitlines():
        name,rel,n,k=line.split('\t')
        for temp in Path('data/temps.txt').read_text().splitlines():
            y=D(1)/(D(temp)*D(k))
            write(-D(1)/(y.exp()-(-y).exp()))
