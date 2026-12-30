from numpy import*
def policy():
	m=angle;i=pi/2;n=lambda e:exp(1j*e);V=array([[r*.55,.28,-.5,0,.35,0,.035]for r in(1,-1)]);w=V.copy()
	def p(e=0,Q=2):
		h=w[r].copy();u=(e or V[r])-h
		for s in linspace(0,1,int(max([80,*abs(u)*500/Q]))):w[r]=h+u*s*s*(3-2*s);yield w.ravel()
		yield from[w.ravel()]*55
	d=lambda l:l+220-440*r+260j
	def k(l,S,v,t,s=i,Q=2):
		e=d(l);h=m(-1j*e)-1.4/abs(e);a=abs(e)+1j*(S-123)-219*n(-s);c=arccos((144603-abs(a)**2)/143493);o=m((251.7*n(c)-285)/a)-.101;j=.276-c;return p([h,o,j,0,s+.087-o-j,m(n(h-v))if v<9 else 0,t/1000],Q)
	def L(l,v,S,t,g,Q=2,o=80,s=1.1,c=i):
		for e,z,u in(o,t,s),(S,t,c),(S,g,c),(o,g,s):yield from k(l,e,v,z,u,Q)
	def x(f):
		b=yield f;b=(b/median(b,(0,1))).T;Z,t,c=b
		if f==0:b[:,:,:60]=1
		elif R>3:b[:,:,175:]=1
		return Z,t,c,(c-Z>.4,t-Z>.4,Z-t>.4,t-c>.52,Z>4.2,Z>4.2,Z-t>.5,b.max(0)<.25)
	def T(f,S=12,U=-420j,o=650,u=1,X=305,s=n(i/2)):
		e,h=where(f);a=(X+1j*(119.5-h))*s;return U+(o-S)*u*(e-159.5+1j*a.imag)/a.real
	def Y(b,Q=-1):e=b.mean();return e,m(Q*((b-e)**2).mean())/2
	for _ in 0,1:
		Z,t,c,A=yield from x(0);z=T((t-Z>.2)&(t>c)&(c>.5),43);g=T(ptp([Z,t,c],0)>.35)
		if not len(g):return
		for R in ((4,5)if A[4].any()else(6,7)if len(z)>250 else(8,)if g.real.std()<40 else(0,1,3,2)):
			r=0
			if R<4:
				l=T(A[R]).mean();r=int(l.real>0)
				if l.imag<-35:continue
			elif R<8:
				r=1-R%2;a=T(A[R],16);l=a[abs(a+d(0)-240j)<180].mean()
			else:l=g.mean()
			j=d(l);U=l-45*j/abs(j);yield from k(U,145,9,30,1.29);u=n(m(-1j*j)-1.4/abs(j));y=lambda f,S=12:T(f,S,U+33j*u,254.4,u,246,n(.0713))
			if R<4:yield from[w.ravel()]*315
			h,t,Z,a=yield from x(r+1)
			if R<4:
				if not a[R].any():return
				l,e=Y(y(a[R]));j,a,c=[(16+20j,25+10j,0),(17,10,i),(-18-36j,-25-26j,0),(21-26j,21-26j,.25)][R];e+=.63*(1-R%2);yield from L(l+j*n(e),e+c,6,11,4);yield from L(a+90*R-135-75j,c,6,4,11)
			elif R==4:
				a=y(h>1.5,2);S,f=Y(a[a.real>0],1);a=y(t<.5,30);W=a[abs(a-S)<24].mean()
			elif R==5:
				a=y(a[R],10);l,e=Y(a[a.real<0]);yield from L(l-12j*n(e),e,7,16,2,1);a=[-.09,1.74,-.77,1.27,-1.13,.11];yield from p(a+[.002],1);r=1
				for e,j in(235,20),(196,20),(196,6):yield from k(10+65j,e,.36,j,i/2,1)
				r=0;yield from p(a+[.028]);yield from p();r=1;yield from L(W-(4.4+5.5j)*n(f),f,39,6,10,.7,115,i-.1,i-.1)
				for e,j in(36,80),(36,62),(-12,56):yield from k(S+e*1j*n(f),j,f,2)
			elif R<8:
				l,e=Y(y(a[R],16));yield from L(l+30j*n(e),e,10,24,6,c=i+.08)
				for j in 0,1,2,5,4,3:yield from k(z.mean()+(2*r-1)*(12-5j),(255,186,124)[j%3],9,6+8*(j>2),.065,1)
			else:
				a=y(h+t-Z>1.8,57);l=a.mean();e=m(-((a-l)**4).mean())/4+pi;l+=11j*n(e);a=i-max([0,abs(d(l))-452])*.002;yield from L(l,e,29,35,24,2,84,1.3,a);yield from p([-.22,1.6,-1,-1.02,.86,-.38,.024]);r=1
				for j in range(6):yield from k(*[(50-29j,190),(11+24j,166)][0<j<5],-.17+i*(j>2),35-10*(1<j<4),.35,1)
				yield from p();r=0;yield from L(l,e,29,24,35,2,84,1.3,a)
			yield from p()
		yield from[w.ravel()]*465
		if R>3:break