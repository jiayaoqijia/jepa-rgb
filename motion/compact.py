from numpy import*
def policy(C=None,H=None):
	N=0
	if H is not None:
		I=(H.sum(1)@[9676,1473,-5495])@(arange(320)-159.5)@[[1709,-979,766,-277,-1793,1147,1383,-505],[-3490,1327,-463,1061,3551,-599,-1303,837],[2796,-724,-286,-1079,-2869,-623,-180,-246]]/2e13;K=array([-1905,-694,2898,0,-2453,-3428,2300,-925])/1000;N=(tanh(I+K)+tanh(I-K))@[1121,-1136,-435,-484,1366,383,128,536]/100
	E=lambda b:b[192:232,80:240].reshape(40,4,40,3).mean((0,2))@[-34+156j,26+130j,-185-123j]
	V=angle;p=pi/2;s=lambda f:exp(1j*f);Y=array([[r*.55,.28,-.5,0,.35,0,.035]for r in(1,-1)]);W=Y.copy()
	def w(f=0,x=2):
		i=W[r].copy();y=(f or Y[r])-i
		for k in linspace(0,1,int(max([80,*abs(y)*500/x]))):W[r]=i+y*k*k*(3-2*k);yield W.ravel()
		yield from[W.ravel()]*55
	d=lambda n:n+220-440*r+260j
	def v(n,j,t,l,k=p,x=2):
		f=d(n);i=V(-1j*f)-1.4/abs(f);a=abs(f)+1j*(j-123)-219*s(-k);Z=arccos((144603-abs(a)**2)/143493);m=V((251.7*s(Z)-285)/a)-.101;e=.276-Z;return w([i,m,e,0,k+.087-m-e,V(s(i-t))if t<9 else 0,l/1000],x)
	def T(n,t,j,l,L,x=2,m=80,k=1.1,Z=p):
		for f,U,y in(m,l,k),(j,l,Z),(j,L,Z),(m,L,k):yield from v(n,f,t,U,y,x)
	def Q(o):
		b=yield o;b=(b/median(b,(0,1))).T;h,l,Z=b
		if o==0:b[:,:,:60]=1
		elif c>3:b[:,:,175:]=1
		return b.T,h,l,Z,(Z-h>.4,l-h>.4,h-l>.4,l-Z>.52,h>4.2,h>4.2,h-l>.5,b.max(0)<.25)
	def P(o,j=12,g=-420j,m=650,y=1,q=305,k=s(p/2)):
		f,i=where(o);a=(q+1j*(119.5-i))*k;return g+(m-j)*y*(f-159.5+1j*a.imag)/a.real
	def X(b,x=-1):f=b.mean();return f,V(x*((b-f)**2).mean())/2
	for _ in 0,1,2:
		I,h,l,Z,R=yield from Q(0);U=P((l-h>.2)&(l>Z)&(Z>.5),43);L=P(ptp([h,l,Z],0)>.35)
		if not len(L):return
		for c in ((4,5)if R[4].any()else(6,7)if len(U)>250 else(8,)if L.real.std()<40 else(0,1,3,2)):
			r=0
			if c<4:
				n=P(R[c]).mean();r=int(n.real>0)
				if n.imag<-35:continue
			elif c<8:
				r=1-c%2;a=P(R[c],16);n=a[abs(a+d(0)-240j)<180].mean()
			else:n=L.mean()
			e=d(n);g=n-45*e/abs(e);yield from v(g,145,9,30,1.29);y=s(V(-1j*e)-1.4/abs(e));u=lambda o,j=12:P(o,j,g+33j*y,254.4,y,246,s(.0713))
			if c<4:yield from[W.ravel()]*315
			K,i,l,h,a=yield from Q(r+1)
			if c<4:
				if not a[c].any():return
				J=c if C is None else abs(E(C/median(C,(0,1)))-E(I)-[4-38j,49-27j,38-6j,42+27j][c]).argmin()
				n,f=X(u(a[c]));e,a,Z=[(16+20j,25+10j,0),(17,10,p),(-18-36j,-25-26j,0),(21-26j,21-26j,.25)][c];f+=.63*(1-c%2);yield from T(n+e*s(f),f+Z,6,11,4);yield from T(a+90*J+N-135-75j,Z,6,4,11)
			elif c==4:
				a=u(i>1.5,2);j,o=X(a[a.real>0],1);a=u(l<.5,30);S=a[abs(a-j)<24].mean()
			elif c==5:
				a=u(a[c],10);n,f=X(a[a.real<0]);yield from T(n-12j*s(f),f,7,16,2,1);a=[-.09,1.74,-.77,1.27,-1.13,.11];yield from w(a+[.002],1);r=1
				for f,e in(235,20),(196,20),(196,6):yield from v(10+65j,f,.36,e,p/2,1)
				r=0;yield from w(a+[.028]);yield from w();r=1;yield from T(S-(4.4+5.5j)*s(o),o,39,6,10,.7,115,p-.1,p-.1)
				for f,e in(36,80),(36,62),(-12,56):yield from v(j+f*1j*s(o),e,o,2)
			elif c<8:
				n,f=X(u(a[c],16));yield from T(n+30j*s(f),f,10,24,6,Z=p+.08)
				for e in 0,1,2,5,4,3:yield from v(U.mean()+(2*r-1)*(12-5j),(255,186,124)[e%3],9,6+8*(e>2),.065,1)
			else:
				a=u(i+l-h>1.8,57);n=a.mean();f=V(-((a-n)**4).mean())/4+pi;n+=11j*s(f);a=p-max([0,abs(d(n))-452])*.002;yield from T(n,f,29,35,24,2,84,1.3,a);yield from w([-.22,1.6,-1,-1.02,.86,-.38,.024]);r=1
				for e in range(6):yield from v(*[(50-29j,190),(11+24j,166)][0<e<5],-.17+p*(e>2),35-10*(1<e<4),.35,1)
				yield from w();r=0;yield from T(n,f,29,24,35,2,84,1.3,a)
			yield from w()
		yield from[W.ravel()]*465
		if c>3:break