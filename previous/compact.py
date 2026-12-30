s=abs
import numpy as v
def policy():
	P=v.angle;a=v.pi/2;r=lambda i:v.exp(1j*i);F=v.array([[i*.55,.28,-.5,0,.35,0,.035]for i in(1,-1)]);x=F.copy()
	def N(i):yield from[x.ravel()]*i
	def u(e=None,n=2.2):
		o=x[i].copy();l=(F[i]if e is None else e)-o;m=int(max(40,s(l[-1])*5000,*s(l)*500/n))
		for r in v.linspace(0,1,m):x[i]=o+l*r*r*(3-2*r);yield x.ravel()
		yield from N(55)
	def G(l):return l+220-440*i+260j
	def L(a,w,l,y,e=a,t=2.2):i=G(a);o=P(-1j*i)-1.4/s(i);n=s(i)+1j*(w-123)-219*r(-e);m=v.arccos((144603-s(n)**2)/143493);d=P((251.7*r(m)-285)/n)-.101;p=.276-m;return u([o,d,p,0,e+.087-d-p,P(r(o-l))if l<9 else 0,y/1000],t)
	def t(m,s,i,l,r,d=2.2,e=72,o=1.134,n=a):
		for(p,v,a)in[(e,l,o),(i,l,n),(i,r,n),(e,r,o)]:yield from L(m,p,s,v,a,d)
	def M(l):i=yield l;return(i/v.median(i,(0,1))).T
	def d(l,r=12):e,o=v.where(l);i=(h+1j*(119.5-o))*K;return f+(J-r)*j*(e-159.5+1j*i.imag)/i.real
	def O(i,r=-1):l=i.mean();return l,P(r*((i-l)**2).mean())/2
	def b():return c-n>.4,w-n>.39,n-w>.42,w-c>.52
	for l in(0,1):
		f,J,j,h,K=-420j,650,1,304.6,r(a/2);y=yield from M(0);y[:,:,:60]=1;n,w,c=y;e=v.ptp(y,0)>.35
		if not e.any():return
		p=d((w-n>.2)&(w>c)&(c>.5),43);l=(n>4.2).any();H=[]
		if l or len(p)>250:
			if not l:q=p.mean()
			for i in(1,0):g=n>4.2 if l else n-w>.5 if i else y.max(0)<.25;m=d(g,16);H.append((5-i if l else 6,m[s(m+G(0)-240j)<180].mean(),i))
		elif d(e).real.std()<40:H=[(7,d(e).mean(),0)]
		else:
			for(o,g)in enumerate(b()):
				m=d(g).mean()
				if m.imag>-35:H.append((o,m,int(m.real>0)))
		for(o,m,i)in H:
			for l in(0,1):
				e=G(m);p=m-(47 if o!=5 else 42)*e/s(e);yield from L(p,145,9,30,1.29);j=r(P(-1j*e)-1.4/s(G(p)));f,J,h,K=p+33j*j,254.4,246,r(.0713)
				if o<4:yield from N(315)
				y=yield from M(i+1);n,w,c=y
				if o>=4:y[:,:,175:]=1;break
				e=d(b()[o])
				if not len(e):return
				p,l=O(e)
				if s(p-m)<15:break
				m=p
			if o<4:n,w,c,e=[(-.63,9-10.5j,25+10j,0),(0,-7,10,a),(-.63,-7+10j,-25-26j,0),(0,0,21-26j,.25)][o];l=P(r(2*(l-n)))/2;yield from t(p+(c-w)*r(l),l+e,6,11,4);yield from t(c+90*o-135-75j,e,6,4,11)
			elif o==4:e=d(n>1.5,2);z,q=O(e[e.real>0],1);e=d(w<.5,30);g=e[s(e-z)<24].mean()
			elif o==5:
				e=d(n>4.2,10);p,l=O(e[e.real<0]);yield from t(p-12j*r(l),l,7,16,2,1);l=[-.09,1.74,-.77,1.27,-1.13,.11];yield from u(l+[.002],1);i=1
				for(p,e)in[(235,20),(196,20),(196,6)]:yield from L(10+65j,p,.36,e,a/2,1)
				i=0;yield from u(l+[.028]);yield from u();i=1;yield from t(g-(4.4+5.5j)*r(q),q,39,6,10,.7,115,a-.1,a-.1)
				for(e,p)in[(36,80),(36,62),(-12,56)]:yield from L(z+e*1j*r(q),p,q,2)
			elif o==6:
				e=d(n-w>.5 if i else y.max(0)<.25,16);p,l=O(e);e=((e-p)/r(l)).imag.max();yield from t(p+1j*(e-8.5)*r(l),l,10,24,6,2.2,80,1.134,a+.08)
				for e in(0,1,2,5,4,3):yield from L(q+(2*i-1)*(14-7j),(255,186,124)[e%3],9,6+8*(e>2),.065,1)
			else:
				e=d(n+w-c>1.8,57);p=e.mean();l=P(-((e-p)**4).sum())/4+v.pi;m=p+11j*r(l);w=a-max(0,s(G(m))-452)*.0021;yield from t(m,l,29,35,24,2.2,84,1.32,w);yield from u([-.22,1.6,-1,-1.02,.86,-.38,.024]);i=1
				for e in range(6):yield from L(*[(50-29j,190),(11+24j,166)][0<e<5],-.17+a*(e>2),35-10*(1<e<4),.35,1)
				yield from u();i=0;yield from t(m,l,29,24,35,2.2,84,1.32,w)
			yield from u()
		yield from N(465)
		if o>=4:break