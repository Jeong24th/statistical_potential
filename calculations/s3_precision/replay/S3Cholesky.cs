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

public class S3Cholesky {
    const MethodImplOptions Inline=MethodImplOptions.AggressiveInlining;
    struct D {
        public V h,l;
        [MethodImpl(Inline)] public D(V a,V b){h=a;l=b;}
        [MethodImpl(Inline)] public D(double a,double b){h=Vector256.Create(a);l=Vector256.Create(b);}
    }
    static readonly V One=Vector256.Create(1.0);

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
    // Independently form exp(a) as (sum (a/4096)^j / j!)^4096.
    [MethodImpl(Inline)] static D exponential(D a){
        if(Avx.MoveMask(Avx.CompareLessThan(a.h,Vector256.Create(-1024.0)))!=0)
            throw new ArithmeticException("exp range");
        V factor=Vector256.Create(1.0/4096.0);
        D r=new D(factor*a.h,factor*a.l);
        D s=coef[24];
        for(int i=23;i>=0;i--)s=add(coef[i],mul(r,s));
        for(int i=0;i<12;i++)s=sq(s);
        return s;
    }
    const int Max=55, Fields=6;
    D[] a=new D[Max*Max],scale0=new D[Max*Max],columns=new D[Max*Max];
    V[] x=new V[Max],y=new V[Max];
    double[] top=new double[4],runner=new double[4],pos=new double[4],neg=new double[4];
    int[] winner=new int[4],other=new int[4];
    [MethodImpl(Inline)] static V gather(double[] z,int j,int n){
        return Vector256.Create(z[j],z[j+n],z[j+n+n],z[j+n+n+n]);
    }
    [MethodImpl(Inline)] static D minusProduct(D c,D t,D b){
        V h=t.h*b.h;
        V e=Fma.MultiplySubtract(t.h,b.h,h);
        e=Fma.MultiplyAdd(t.l,b.h,Fma.MultiplyAdd(t.h,b.l,e));
        V hh=c.h-h, z=hh-c.h;
        V ll=(c.h-(hh-z))-(h+z);
        V l=ll+(c.l-e);
        V hi=hh+l;
        return new D(hi,l-(hi-hh));
    }
    // K = L L^T, W=L^(-1). Use a right-looking Cholesky update.
    // The upper triangle holds L^T with reciprocals on its diagonal.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    void sweep(int n) {
        D[] m=a,c=columns;
        for(int k=0;k<n;k++){
            int r=k*n;
            if(Avx.MoveMask(Avx.CompareGreaterThan(m[r+k].h,V.Zero))!=15)throw new ArithmeticException("Cholesky pivot");
            D d=inv(root(m[r+k]));
            m[r+k]=d;
            for(int i=k+1;i<n;i++)m[r+i]=mul(d,m[r+i]);
            for(int i=k+1;i<n;i++){
                D t=m[r+i];int rr=i*n;
                for(int j=i;j<n;j++)m[rr+j]=minusProduct(m[rr+j],t,m[r+j]);
            }
        }
        // Each column of W by forward substitution, stored column major.
        for(int j=0;j<n;j++){
            int r=j*n;
            c[r+j]=m[r+j];
            for(int k=j+1;k<n;k++)c[r+k]=default(D);
            for(int k=j;k<n;k++){
                if(k>j)c[r+k]=mul(c[r+k],m[k*n+k]);
                D w=c[r+k];
                for(int i=k+1;i<n;i++)c[r+i]=minusProduct(c[r+i],w,m[k*n+i]);
            }
        }
        // Negative K inverse as negative Gram matrix for the shared ranking routine.
        for(int i=0;i<n;i++)for(int j=i;j<n;j++){
            D sum=default(D);
            for(int k=n-1;k>=j;k--)sum=minusProduct(sum,c[i*n+k],c[j*n+k]);
            m[i*n+j]=sum;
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
            Parallel.For<S3Cholesky>(0,(count+chunk-1)/chunk,po,()=>new S3Cholesky(),(group,state,m)=>{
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
