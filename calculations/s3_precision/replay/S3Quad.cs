// Four binary64 limbs per real. Vector lanes are independent, not extra limbs.
// Error-free TwoSum and FMA product residuals. Graded expansion truncation:
// products of limb i and j enter bin i+j, their residuals enter i+j+1.
// Four bins retain through third order in the unit roundoff. A full renorm
// is applied after each operation, or after a complete dot product.
using System;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Globalization;
using System.Threading.Tasks;
using V=System.Runtime.Intrinsics.Vector256<double>;
public class S3Quad {
    const MethodImplOptions Inline=MethodImplOptions.AggressiveInlining;
    struct D {
        public V h,l,m,q;
        [MethodImpl(Inline)] public D(V a,V b,V c,V d){h=a;l=b;m=c;q=d;}
        [MethodImpl(Inline)] public D(V a,V b){h=a;l=b;m=V.Zero;q=V.Zero;}
    }
    static readonly V One=Vector256.Create(1.0);
    static D[] coef;
    static D Ln2;
    static D Read(BinaryReader r){
        return new D(Vector256.Create(r.ReadDouble()),Vector256.Create(r.ReadDouble()),
                     Vector256.Create(r.ReadDouble()),Vector256.Create(r.ReadDouble()));
    }
    [MethodImpl(Inline)] static V inc(ref V a,V b) {
        var h=a+b; var t=h-a; var e=(a-(h-t))+(b-t); a=h;return e;
    }
    [MethodImpl(Inline)] static D plus(V a,V b) {
        V e=inc(ref a,b); return new D(a,e);
    }
    [MethodImpl(Inline)] static D norm(D a){
        // Cascades handle cancellation leading to a smaller first component.
        a.q=inc(ref a.m,a.q);a.m=inc(ref a.l,a.m);a.l=inc(ref a.h,a.l);
        a.q=inc(ref a.m,a.q);a.m=inc(ref a.l,a.m);
        a.q=inc(ref a.m,a.q);
        return a;
    }
    [MethodImpl(Inline)] static D add(D a,D b){
        var e=inc(ref a.h,b.h);
        var f=inc(ref a.l,b.l);
        var g=inc(ref a.l,e);
        a.q+=inc(ref a.m,b.m)+inc(ref a.m,f)+inc(ref a.m,g)+b.q;
        return norm(a);
    }
    [MethodImpl(Inline)] static D negD(D a){return new D(-a.h,-a.l,-a.m,-a.q);}
    [MethodImpl(Inline)] static D sub(D a,D b){return add(a,negD(b));}
    // Accumulate a*b onto s without renormalizing its bins.
    [MethodImpl(Inline)] static void mac(ref D s, in D a, in D b){
        V h=a.h*b.h;
        V l=Fma.MultiplySubtract(a.h,b.h,h);
        V a1=a.h*b.l,a2=a.l*b.h;
        V e1=Fma.MultiplySubtract(a.h,b.l,a1),e2=Fma.MultiplySubtract(a.l,b.h,a2);
        V b1=a.l*b.l,b2=a.h*b.m,b3=a.m*b.h;
        V c1=Fma.MultiplySubtract(a.l,b.l,b1),c2=Fma.MultiplySubtract(a.h,b.m,b2),c3=Fma.MultiplySubtract(a.m,b.h,b3);
        V u=Fma.MultiplyAdd(a.q,b.h,a.h*b.q)+Fma.MultiplyAdd(a.l,b.m,a.m*b.l);
        V v=inc(ref s.h,h);
        // Combine coefficients from the same order before merging with s.
        V f=inc(ref a1,a2);
        V g=inc(ref l,v);
        V k=inc(ref a1,l);
        V out1=inc(ref s.l,a1);
        V low1=inc(ref b1,b2),low2=inc(ref e1,e2);
        V low3=inc(ref f,g),low4=inc(ref k,out1);
        V low5=inc(ref b1,b3),low6=inc(ref f,k);
        V low7=inc(ref b1,e1),low8=inc(ref b1,f);
        V low9=inc(ref s.m,b1);
        s.q+=((low1+low2)+(low3+low4))+((low5+low6)+(low7+low8))+low9+(c1+c2+c3)+u;
    }
    [MethodImpl(Inline)] static D mul(D a,D b){
        D z=default(D); mac(ref z,in a,in b);return norm(z);
    }
    [MethodImpl(Inline)] static D sq(D a){return mul(a,a);}
    [MethodImpl(Inline)] static D inv(D a){
        // Newton doubling from a corrected binary64 reciprocal.
        var x=One/a.h;
        var err=Fma.MultiplyAdd(-x,a.h,One)-x*a.l;
        D q=plus(x,x*err);
        D r=sub(new D(One,V.Zero),mul(a,q));
        return add(q,mul(q,r));
    }
    [MethodImpl(Inline)] static D root(D a){
        var x=Avx.Sqrt(a.h);
        var err=Fma.MultiplyAdd(-x,x,a.h)+a.l;
        D q=plus(x,err/(x+x));
        D half=new D(Vector256.Create(0.5),V.Zero);
        return add(q,mul(mul(sub(a,sq(q)),half),inv(q)));
    }
    [MethodImpl(Inline)] static D exponential(D a){
        V count=Avx.RoundToNearestInteger(a.h*Vector256.Create(1.4426950408889634));
        var r=sub(a,mul(Ln2,new D(count,V.Zero)));
        if(Avx.MoveMask(Avx.CompareLessThan(count,Vector256.Create(-1022.0)))!=0)
            throw new ArithmeticException("exp range");
        var k=Avx2.ConvertToVector256Int64(Avx.ConvertToVector128Int32(count+Vector256.Create(1023.0)));
        var z=Avx2.ShiftLeftLogical(k,52).AsDouble();
        D s=coef[40];
        for(int i=39;i>=0;i--){
            D v=coef[i];mac(ref v,in r,in s);s=norm(v);
        }
        return new D(z*s.h,z*s.l,z*s.m,z*s.q);
    }
    const int Max=55,Fields=6;
    D[] a=new D[Max*Max],scale0=new D[Max*Max],columns=new D[Max*Max];
    V[] x=new V[Max],y=new V[Max];
    double[] top=new double[4],runner=new double[4],pos=new double[4],neg=new double[4];
    int[] winner=new int[4],other=new int[4];
    [MethodImpl(Inline)] static V gather(double[] z,int j,int n){
        return Vector256.Create(z[j],z[j+n],z[j+n+n],z[j+n+n+n]);
    }
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void sweep(int n) {
        D[] m=a,c=columns;
        // Lower Cholesky in m (upper triangle holds original K). Store
        // negative L in lower triangle to simplify forward substitution.
        for(int i=0;i<n;i++)for(int j=0;j<=i;j++){
            D t=default(D);
            for(int k=0;k<j;k++)mac(ref t,in m[i*n+k],in m[j*n+k]);
            D r=sub(m[j*n+i],norm(t));
            if(i==j){
                if(Avx.MoveMask(Avx.CompareGreaterThan(r.h,V.Zero))!=15)throw new ArithmeticException("Cholesky pivot");
                m[i*n+i]=inv(root(r));
            }else m[i*n+j]=negD(mul(r,m[j*n+j]));
        }
        for(int j=0;j<n;j++){
            c[j*n+j]=m[j*n+j];
            for(int i=j+1;i<n;i++){
                D t=default(D);
                for(int k=j;k<i;k++)mac(ref t,in m[i*n+k],in c[j*n+k]);
                c[j*n+i]=mul(norm(t),m[i*n+i]);
            }
        }
        for(int i=0;i<n;i++)for(int j=i;j<n;j++){
            D t=default(D);
            for(int k=j;k<n;k++)mac(ref t,in c[i*n+k],in c[j*n+k]);
            m[i*n+j]=negD(norm(t));
        }
    }
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void batch(double[] z,int offset,int n,D alpha,double[] result,int start){
        for(int i=0;i<n;i++){
            x[i]=gather(z,offset+2*i,2*n); y[i]=gather(z,offset+2*i+1,2*n);
            a[i*n+i]=new D(One,V.Zero);
        }
        for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
            D d2=add(sq(plus(x[i],-x[j])),sq(plus(y[i],-y[j])));
            D K=exponential(mul(alpha,d2));
            a[i*n+j]=K;
            scale0[i*n+j]=mul(root(d2),K);
        }
        sweep(n);
        Array.Clear(top);Array.Clear(runner);Array.Clear(pos);Array.Clear(neg);
        V maxDiag=V.Zero;
        for(int i=0;i<n;i++){
            maxDiag=Avx.Max(maxDiag,-a[i*n+i].h);
            for(int j=i+1;j<n;j++){
                int slot=i*n+j; D u=mul(a[slot],scale0[slot]);
                for(int b=0;b<4;b++){
                    double score=-u.h.GetElement(b),ab=Math.Abs(score);
                    if(!Double.IsFinite(ab))throw new ArithmeticException("nonfinite score");
                    if(ab>top[b]){
                        runner[b]=top[b];other[b]=winner[b];top[b]=ab;winner[b]=55*i+j;
                    }else if(ab>runner[b]){runner[b]=ab;other[b]=55*i+j;}
                    if(score>pos[b])pos[b]=score;
                    if(-score>neg[b])neg[b]=-score;
                }
            }
        }
        for(int b=0;b<4;b++){
            int o=(start+b)*Fields;
            if(!(top[b]>0))throw new ArithmeticException("tie");
            result[o]=winner[b];result[o+1]=other[b];
            result[o+2]=(pos[b]-neg[b])/top[b];
            result[o+3]=(top[b]-runner[b])/top[b];
            result[o+4]=maxDiag.GetElement(b);
            result[o+5]=top[b];
        }
    }
    public static void Run(string directory,int workers,int first,int stop,int count,string output) {
        if(!Avx2.IsSupported||!Fma.IsSupported||!BitConverter.IsLittleEndian)throw new Exception("need x64 AVX2/FMA");
        var clock=System.Diagnostics.Stopwatch.StartNew();
        string[] lines=File.ReadAllLines(Path.Combine(directory,"data/plan.tsv"));
        var consts=File.ReadAllBytes(Path.Combine(directory,"quadcoeffs.bin"));
        using var br=new BinaryReader(new MemoryStream(consts));
        Ln2=Read(br);coef=new D[41];
        for(int i=0;i<41;i++)coef[i]=Read(br);
        D[] exps=new D[25*lines.Length];
        for(int i=0;i<exps.Length;i++)exps[i]=Read(br);
        string dest=Path.Combine(directory,output);
        Directory.CreateDirectory(dest);
        var po=new ParallelOptions{MaxDegreeOfParallelism=workers};
        if(count%4!=0||count>45000)throw new ArgumentException("count");
        for (int row=first;row<Math.Min(stop,lines.Length);row++){
            var words=lines[row].Split('\t');
            string filename=Path.Combine(dest,words[0]+".bin");
            if(File.Exists(filename)) throw new IOException("Use a new work directory");
            int n=int.Parse(words[2]); int stride=2*n;
            double[] z=new double[count*stride];
            using(var src=File.OpenRead(Path.Combine(directory,words[1]))) src.ReadExactly(System.Runtime.InteropServices.MemoryMarshal.AsBytes(z.AsSpan()));
            double[] result=new double[count*Fields];
            double t=clock.Elapsed.TotalSeconds;
            int chunk=60;
            Parallel.For<S3Quad>(0,(count+chunk-1)/chunk,po,()=>new S3Quad(),(group,state,m)=>{
                int last=Math.Min(count,(group+1)*chunk);
                for(int j=group*chunk;j<last;j+=4) m.batch(z,j*stride,n,exps[25*row+j/1800],result,j);
                return m;
            }, m=>{});
            using(var f=File.Open(filename+".partial",FileMode.Create,FileAccess.Write))
                f.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(result.AsSpan()));
            File.Move(filename+".partial",filename,true);
            double time=clock.Elapsed.TotalSeconds;
            string line=String.Format(CultureInfo.InvariantCulture,"[{0:0.00}s] {1} {2} shots {3:0.00}s {4:0} shots/s",time,words[0],count,time-t,count/(time-t));
            Console.WriteLine(line);
            File.AppendAllText(Path.Combine(dest,"runs.log"),line+Environment.NewLine);
        }
    }
}
