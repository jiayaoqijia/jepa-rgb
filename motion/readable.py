from numpy import*
def policy(C=None,H=None):
 N=0
 if H is not None:
  I=(H.sum(1)@[9676,1473,-5495])@(arange(320)-159.5)@[[1709,-979,766,-277,-1793,1147,1383,-505],[-3490,1327,-463,1061,3551,-599,-1303,837],[2796,-724,-286,-1079,-2869,-623,-180,-246]]/2e13;K=array([-1905,-694,2898,0,-2453,-3428,2300,-925])/1000;N=(tanh(I+K)+tanh(I-K))@[1121,-1136,-435,-484,1366,383,128,536]/100
 E=lambda x:x[192:232,80:240].reshape(40,4,40,3).mean((0,2))@[-34+156j,26+130j,-185-123j]
 A=angle;B=pi/2;R=lambda a:exp(1j*a);F=array([[i*.55,.28,-.5,0,.35,0,.035]for i in(1,-1)]);X=F.copy()
 def M(a=0,s=2):
  u=X[i].copy();d=(a or F[i])-u
  for t in linspace(0,1,int(max([80,*abs(d)*500/s]))):X[i]=u+d*t*t*(3-2*t);yield X.ravel()
  yield from[X.ravel()]*55
 D=lambda p:p+220-440*i+260j
 def L(p,z,y,g,t=B,s=2):
  a=D(p);u=A(-1j*a)-1.4/abs(a);v=abs(a)+1j*(z-123)-219*R(-t);b=arccos((144603-abs(v)**2)/143493);h=A((251.7*R(b)-285)/v)-.101;e=.276-b;return M([u,h,e,0,t+.087-h-e,A(R(u-y))if y<9 else 0,g/1000],s)
 def P(p,y,z,g,w,s=2,h=80,t=1.1,b=B):
  for a,c,d in(h,g,t),(z,g,b),(z,w,b),(h,w,t):yield from L(p,a,y,c,d,s)
 def V(k):
  x=yield k;x=(x/median(x,(0,1))).T;r,g,b=x
  if k==0:x[:,:,:60]=1
  elif j>3:x[:,:,175:]=1
  return x.T,r,g,b,(b-r>.4,g-r>.4,r-g>.4,g-b>.52,r>4.2,r>4.2,r-g>.5,x.max(0)<.25)
 def Z(k,z=12,m=-420j,h=650,d=1,f=305,t=R(B/2)):
  a,u=where(k);v=(f+1j*(119.5-u))*t;return m+(h-z)*d*(a-159.5+1j*v.imag)/v.real
 def O(x,s=-1):a=x.mean();return a,A(s*((x-a)**2).mean())/2
 for _ in 0,1,2:
  I,r,g,b,l=yield from V(0);c=Z((g-r>.2)&(g>b)&(b>.5),43);w=Z(ptp([r,g,b],0)>.35)
  if not len(w):return
  for j in ((4,5)if l[4].any()else(6,7)if len(c)>250 else(8,)if w.real.std()<40 else(0,1,3,2)):
   i=0
   if j<4:
    p=Z(l[j]).mean();i=int(p.real>0)
    if p.imag<-35:continue
   elif j<8:
    i=1-j%2;v=Z(l[j],16);p=v[abs(v+D(0)-240j)<180].mean()
   else:p=w.mean()
   e=D(p);m=p-45*e/abs(e);yield from L(m,145,9,30,1.29);d=R(A(-1j*e)-1.4/abs(e));G=lambda k,z=12:Z(k,z,m+33j*d,254.4,d,246,R(.0713))
   if j<4:yield from[X.ravel()]*315
   K,u,g,r,v=yield from V(i+1)
   if j<4:
    if not v[j].any():return
    J=j if C is None else abs(E(C/median(C,(0,1)))-E(I)-[4-38j,49-27j,38-6j,42+27j][j]).argmin()
    p,a=O(G(v[j]));e,v,b=[(16+20j,25+10j,0),(17,10,B),(-18-36j,-25-26j,0),(21-26j,21-26j,.25)][j];a+=.63*(1-j%2);yield from P(p+e*R(a),a+b,6,11,4);yield from P(v+90*J+N-135-75j,b,6,4,11)
   elif j==4:
    v=G(u>1.5,2);z,k=O(v[v.real>0],1);v=G(g<.5,30);o=v[abs(v-z)<24].mean()
   elif j==5:
    v=G(v[j],10);p,a=O(v[v.real<0]);yield from P(p-12j*R(a),a,7,16,2,1);v=[-.09,1.74,-.77,1.27,-1.13,.11];yield from M(v+[.002],1);i=1
    for a,e in(235,20),(196,20),(196,6):yield from L(10+65j,a,.36,e,B/2,1)
    i=0;yield from M(v+[.028]);yield from M();i=1;yield from P(o-(4.4+5.5j)*R(k),k,39,6,10,.7,115,B-.1,B-.1)
    for a,e in(36,80),(36,62),(-12,56):yield from L(z+a*1j*R(k),e,k,2)
   elif j<8:
    p,a=O(G(v[j],16));yield from P(p+30j*R(a),a,10,24,6,b=B+.08)
    for e in 0,1,2,5,4,3:yield from L(c.mean()+(2*i-1)*(12-5j),(255,186,124)[e%3],9,6+8*(e>2),.065,1)
   else:
    v=G(u+g-r>1.8,57);p=v.mean();a=A(-((v-p)**4).mean())/4+pi;p+=11j*R(a);v=B-max([0,abs(D(p))-452])*.002;yield from P(p,a,29,35,24,2,84,1.3,v);yield from M([-.22,1.6,-1,-1.02,.86,-.38,.024]);i=1
    for e in range(6):yield from L(*[(50-29j,190),(11+24j,166)][0<e<5],-.17+B*(e>2),35-10*(1<e<4),.35,1)
    yield from M();i=0;yield from P(p,a,29,24,35,2,84,1.3,v)
   yield from M()
  yield from[X.ravel()]*465
  if j>3:break
