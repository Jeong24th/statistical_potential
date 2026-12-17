// Four independent shots per vector. Each real number is a pair of binary64
// components. TwoSum and fused product residuals, no unsafe code, no fast math.
using System;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Globalization;
using System.Threading.Tasks;
using V=System.Runtime.Intrinsics.Vector256<double>;

public class S3Kernel {
    const MethodImplOptions Inline=MethodImplOptions.AggressiveInlining;
    struct D {
        public V h,l;
        [MethodImpl(Inline)] public D(V a,V b){h=a;l=b;}
        [MethodImpl(Inline)] public D(double a,double b){h=Vector256.Create(a);l=Vector256.Create(b);}
    }
    static readonly V One=Vector256.Create(1.0);
    static readonly D Ln2=new D(0.6931471805599453,2.3190468138462996e-17);
    static D[] coef;
    [MethodImpl(Inline)] static D plus(V a,V b){
        var h=a+b; var t=h-a; return new D(h,(a-(h-t))+(b-t));
    }
    [MethodImpl(Inline)] static D norm(V a,V b){
        var h=a+b; return new D(h,b-(h-a));
    }
    [MethodImpl(Inline)] static D add(D a,D b){
        var w=plus(a.h,b.h); return norm(w.h,w.l+(a.l+b.l));
    }
    [MethodImpl(Inline)] static D sub(D a,D b){
        var w=plus(a.h,-b.h); return norm(w.h,w.l+(a.l-b.l));
    }
    [MethodImpl(Inline)] static D mul(D a,D b){
        var h=a.h*b.h; var e=Fma.MultiplySubtract(a.h,b.h,h);
        return norm(h,Fma.MultiplyAdd(a.l,b.h,Fma.MultiplyAdd(a.h,b.l,e)));
    }
    [MethodImpl(Inline)] static D sq(D a){
        var h=a.h*a.h; var e=Fma.MultiplySubtract(a.h,a.h,h);
        return norm(h,Fma.MultiplyAdd(a.h+a.h,a.l,e));
    }
    [MethodImpl(Inline)] static D inv(D a){
        var x=One/a.h;
        var err=Fma.MultiplyAdd(-x,a.h,One)-x*a.l;
        return norm(x,x*err);
    }
    [MethodImpl(Inline)] static D root(D a){
        var x=Avx.Sqrt(a.h);
        var err=Fma.MultiplyAdd(-x,x,a.h)+a.l;
        return norm(x,err/(x+x));
    }
    // Argument reduction by the nearest multiple of log(2); |r|<=0.347.
    // Use high-precision Horner coefficients through degree 24.
    [MethodImpl(Inline)] static D exponential(D a){
        V count=Avx.RoundToNearestInteger(a.h*Vector256.Create(1.4426950408889634));
        var r=sub(a,mul(Ln2,new D(count,V.Zero)));
        if(Avx.MoveMask(Avx.CompareLessThan(count,Vector256.Create(-1022.0)))!=0)
            throw new ArithmeticException("exp range");
        var k=Avx2.ConvertToVector256Int64(Avx.ConvertToVector128Int32(count+Vector256.Create(1023.0)));
        var scale=Avx2.ShiftLeftLogical(k,52).AsDouble();
        D s=coef[24];
        for(int i=23;i>=0;i--) s=add(coef[i],mul(r,s));
        return new D(scale*s.h,scale*s.l);
    }
    const int Max=55;
    D[] a=new D[Max*Max], scale0=new D[Max*Max], v=new D[Max], w=new D[Max];
    V[] x=new V[Max],y=new V[Max];
    double[] top=new double[4],runner=new double[4],pos=new double[4],neg=new double[4];
    int[] winner=new int[4],other=new int[4];
    [MethodImpl(Inline)] static V gather(double[] z,int j,int n){
        return Vector256.Create(z[j],z[j+n],z[j+n+n],z[j+n+n+n]);
    }
    // A symmetric sweep in place. After k steps the unswept block is the
    // Schur complement, and the fully swept block is the negative inverse.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void sweep(int n){
        D[] aa=a,vv=v,ww=w;
        for(int k=0;k<n;k++){
            D q=inv(aa[k*n+k]);
            if(Avx.MoveMask(Avx.CompareGreaterThan(q.h,V.Zero))!=15)throw new ArithmeticException("pivot");
            for(int j=0;j<n;j++){
                D z=aa[(j<k)?j*n+k:k*n+j];
                vv[j]=z;ww[j]=mul(z,q);
            }
            for(int i=0;i<n;i++){
                if(i==k)continue;
                D t=vv[i];
                int row=i*n;
                for(int j=i;j<n;j++){
                    // A_ij -= (A_ik/pivot) A_kj. Pivot column is overwritten below.
                    D b=ww[j], c=aa[row+j];
                    V h=t.h*b.h;
                    V e=Fma.MultiplySubtract(t.h,b.h,h);
                    e=Fma.MultiplyAdd(t.l,b.h,Fma.MultiplyAdd(t.h,b.l,e));
                    V hh=c.h-h, z=hh-c.h;
                    V ll=(c.h-(hh-z))-(h+z);
                    V l=ll+(c.l-e);
                    V hi=hh+l;
                    aa[row+j]=new D(hi,l-(hi-hh));
                }
            }
            for(int j=0;j<k;j++)aa[j*n+k]=ww[j];
            for(int j=k+1;j<n;j++)aa[k*n+j]=ww[j];
            aa[k*n+k]=new D(-q.h,-q.l);
        }
    }
    public const int Fields=6;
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
        var consts=File.ReadAllBytes(Path.Combine(directory,"coeffs.bin"));
        using var br=new BinaryReader(new MemoryStream(consts));
        coef=new D[25];
        for(int i=0;i<25;i++)coef[i]=new D(br.ReadDouble(),br.ReadDouble());
        D[] exps=new D[25*lines.Length];
        for(int i=0;i<exps.Length;i++)exps[i]=new D(br.ReadDouble(),br.ReadDouble());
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
            Parallel.For<S3Kernel>(0,(count+chunk-1)/chunk,po,()=>new S3Kernel(),(group,state,m)=>{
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
