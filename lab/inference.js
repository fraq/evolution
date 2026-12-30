/* Offline mirror of photos/cross_section.py and anatomy/model.py.
   The browser only receives the twenty training cases. */
(function(root) {
  'use strict';
  const dot = (a,b) => a.reduce((s,v,i) => s+v*b[i],0);
  const mean = a => a.reduce((s,v)=>s+v,0)/a.length;
  const minus = (a,b) => a.map((v,i)=>v-b[i]);
  const distance = (a,b) => Math.hypot(...minus(a,b));
  const sumRows = (rows,w) => {
    const s = new Float64Array(rows[0].length);
    rows.forEach((row,i)=>{for(let j=0;j<s.length;j++)s[j]+=row[j]*w[i];});
    return Array.from(s);
  };
  // Cholesky solve for the small, positive definite dual ridge system.
  function solve(A,b) {
    const y = [];
    for(let i=0;i<A.length;i++){
      for(let j=0;j<=i;j++){
        let v=A[i][j];
        for(let k=0;k<j;k++)v-=A[i][k]*A[j][k];
        A[i][j]=i===j?Math.sqrt(v):v/A[j][j];
      }
      let v=b[i];
      for(let j=0;j<i;j++)v-=A[i][j]*y[j];
      y.push(v/A[i][i]);
    }
    for(let i=y.length-1;i>=0;i--){
      for(let j=i+1;j<y.length;j++)y[i]-=A[j][i]*y[j];
      y[i]/=A[i][i];
    }
    return y;
  }
  function weights(rows, profile, height, method='contour'){
    const n=rows.length, uniform=rows.map(()=>1/n);
    const sizes=rows.map(r=>r.height), avg=mean(sizes);
    const diff=sizes.map(s=>s-avg), ss=dot(diff,diff);
    const base=height?diff.map(d=>1/n+(height-avg)*d/ss):uniform;
    if(method==='linear')return base;
    const profiles=rows.map(r=>r.profile);
    const center=sumRows(profiles,uniform);
    const slope=height?sumRows(profiles,diff.map(d=>d/ss)):center.map(()=>0);
    const residual=(x,size)=>x.map((v,i)=>v-center[i]-(size-avg)*slope[i]);
    const Z=profiles.map((x,i)=>residual(x,sizes[i]));
    const noise=mean(Z.map(z=>dot(z,z)));
    const q=residual(profile,height||avg);
    const kernel=Z.map((a,i)=>Z.map((b,j)=>dot(a,b)+(i===j?noise:0)));
    const correction=solve(kernel,Z.map(z=>dot(z,q)));
    return base.map((v,i)=>v+correction[i]);
  }
  function quantile(values,p){
    const a=values.slice().sort((x,y)=>x-y);
    const idx=Math.max(0,Math.min(a.length-1,p*(a.length+1)-1));
    const lo=Math.floor(idx);
    return a[lo]+(a[Math.ceil(idx)]-a[lo])*(idx-lo);
  }
  function orient(rows,raw){
    const center=sumRows(rows.map(r=>r.profile),rows.map(()=>1/rows.length));
    const options=[];
    for(const x of [false,true])for(const y of [false,true]){
      const p=raw.map(([a,b])=>x?[-b,-a]:[a,b]);
      if(y)p.reverse();
      const f=p.flat();
      options.push({x,y,f,error:distance(f,center)});
    }
    options.sort((a,b)=>a.error-b.error);
    const best=options[0];
    return {...best, margin:1-best.error/Math.max(1e-12,options[1].error),
      outside:best.error>Math.max(...rows.map(r=>distance(r.profile,center)))};
  }
  function dimensions(atlas,rows,q,h,method){
    const actual=r=>atlas.keys.map(k=>r.targets[k]/(h?1:r.height));
    const reg=(train,x,size)=>sumRows(train.map(actual),weights(train,x,size,method));
    const central=reg(rows,q,h);
    // Paired residuals retain the between-bone covariance. The test case has
    // already been removed before any of these inner fits.
    const samples=rows.map((r,i)=>{
      const inner=rows.filter((_,k)=>k!==i);
      const err=minus(actual(r),reg(inner,r.profile,h?r.height:null));
      return reg(inner,q,h).map((v,j)=>v+err[j]);
    });
    const object=row=>Object.fromEntries(atlas.keys.map((k,i)=>[k,row[i]]));
    const values=object(central);
    const ranges=Object.fromEntries(atlas.keys.map((key,i)=>{
      const col=samples.map(r=>r[i]);
      return [key,[.05,.25,.75,.95].map(p=>quantile(col,p))];
    }));
    return {values,ranges,samples:samples.map(object)};
  }
  function surface(atlas, rows, profile, alt=-1) {
    const rays=r=>r.ray;
    const reg=(train,x)=>sumRows(train.map(rays),weights(train,x,null));
    const depths=reg(rows,profile);
    if(alt>=0){
      const inner=rows.filter((_,i)=>i!==alt);
      const err=minus(rays(rows[alt]),reg(inner,rows[alt].profile));
      for(let j=0;j<depths.length;j++) depths[j]+=err[j];
    }
    const joints=sumRows(rows.map(r=>r.joints.flat()),weights(rows,profile,null));
    const vertices=[], triangles=[];
    const ring=64;
    let pinches=0;
    for(let i=0;i<80;i++){
      const lo=profile[2*i], hi=profile[2*i+1];
      for(let k=0;k<ring;k++){
        const j=k<=32?k:ring-k;
        const u=(1-Math.cos(Math.PI*j/32))/2;
        const t=2*(i*33+j);
        let a=depths[t], b=depths[t+1];
        if(a>b){a=b=(a+b)/2;pinches++;}
        const y=k<=32?a:b;
        vertices.push([lo+(hi-lo)*u,-(i+.5)/80,-y/atlas.rayScale]);
        if(i>0) {
          const A=(i-1)*ring+k, B=(i-1)*ring+(k+1)%ring;
          triangles.push([A,A+ring,B],[B,A+ring,B+ring]);
        }
      }
    }
    for(const k of [0,79]){
      const p=vertices.length, r=ring*k;
      const slice=vertices.slice(r,r+ring);
      vertices.push([mean(slice.map(v=>v[0])),slice[0][1],mean(slice.map(v=>v[2]))]);
      for(let j=0;j<ring;j++){
        const a=r+j,b=r+(j+1)%ring;
        triangles.push(k===0?[p,a,b]:[p,b,a]);
      }
    }
    return {vertices,triangles,hip:[joints[0],joints[2],-joints[1]],knee:[joints[3],joints[5],-joints[4]],pinches};
  }
  function infer(atlas, obs, mmPerPixel=null, options={}){
    const rows=atlas.records.filter(r=>r.id!==options.exclude);
    if(options.exclude && rows.length===atlas.records.length)throw Error('Неизвестный образец.');
    const {front,heightPx}=obs;
    if(!Number.isFinite(heightPx)||heightPx<=0||front.length!==80||
      !front.every(p=>p.length===2&&p.every(Number.isFinite)&&p[0]<p[1]))throw Error('Неверные границы силуэта.');
    if(mmPerPixel!==null&&(!Number.isFinite(mmPerPixel)||mmPerPixel<=0))throw Error('Проверьте масштаб.');
    const height=mmPerPixel===null?null:heightPx*mmPerPixel;
    const center=mean(front.flat());
    const raw=front.map(row=>row.map(v=>(v-center)/heightPx));
    const choice=orient(rows,raw);
    let q=choice.f;
    if(options.flipX)q=q.map((_,i)=>-choice.f[i^1]);
    if(options.flipY)q=q.map((_,i)=>q[158-2*Math.floor(i/2)+i%2]);
    const sizes=rows.map(r=>r.height);
    const range=[Math.min(...sizes),Math.max(...sizes)];
    const extrapolated=height!==null&&(height<range[0]||height>range[1]);
    const method=options.method||'contour';
    const stats=dimensions(atlas,rows,q,height,method);
    const order=stats.samples.map((r,i)=>i).sort((a,b)=>stats.samples[a].shank-stats.samples[b].shank);
    // Representative joint scenarios near the 15th and 85th percentiles, not bounds on all coordinates.
    const alt=options.variant==='short'?order[Math.floor(order.length*.15)]:
      options.variant==='long'?order[Math.floor(order.length*.85)]:-1;
    return {height,shape:surface(atlas,rows,q,alt),choice,profile:q,method,
      ...stats, selected:alt<0?stats.values:stats.samples[alt], sample:alt<0?null:rows[alt].id,
      range,extrapolated,n:rows.length};
  }
  const api={infer,weights,quantile,orient};
  if(typeof module!=='undefined')module.exports=api;
  root.EvolutionInference=api;
})(globalThis);
