'use strict';
const Evolution = (() => {
  const mean = values => values.reduce((a,b)=>a+b,0)/values.length;
  const methods = ['mean','ratio','linear'];
  const omit = (rows,i) => rows.filter((_,k)=>k!==i);
  function fit(rows) {
    if (rows.length<2 || rows.some(({x,y})=>![x,y].every(v=>Number.isFinite(v)&&v>0))) throw Error('Некорректные данные');
    const x0=mean(rows.map(r=>r.x)), y0=mean(rows.map(r=>r.y));
    const slope=mean(rows.map(r=>(r.x-x0)*(r.y-y0)))/mean(rows.map(r=>(r.x-x0)**2));
    if(!Number.isFinite(slope)) throw Error('Нет вариации длины бедра');
    const ratio=mean(rows.map(r=>r.y/r.x));
    return {mean:()=>y0,ratio:x=>x*ratio,linear:x=>y0+slope*(x-x0),slope,intercept:y0-slope*x0};
  }
  // Estimate error scale solely on the training subjects in each outer fold.
  function radius(rows) {
    const errors=rows.map(({x,y},i)=>Math.abs(fit(omit(rows,i)).linear(x)-y)).sort((a,b)=>a-b);
    return errors[Math.ceil(0.9*errors.length)-1];
  }
  function evaluate(rows) {
    if(new Set(rows.map(r=>r.id)).size!==rows.length) throw Error('Повтор ID');
    const folds=rows.map(({id,x,y},i)=>{
      const train=omit(rows,i), m=fit(train), half=radius(train);
      return {id,x,y,...Object.fromEntries(methods.map(k=>[k,m[k](x)])),half};
    });
    const stats=Object.fromEntries(methods.map(k=>{
      const errors=folds.map(r=>r[k]-r.y);
      return [k,{mae:mean(errors.map(Math.abs)),rmse:Math.sqrt(mean(errors.map(e=>e*e))),max:Math.max(...errors.map(Math.abs))}];
    }));
    return {folds,stats,covered:folds.filter(r=>Math.abs(r.linear-r.y)<=r.half).length};
  }
  function measure(points,mm) {
    if(points.length!==4 || !Number.isFinite(mm)||mm<=0) throw Error('Укажите положительный масштаб');
    const len=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);
    const bone=len(points[0],points[1]), ref=len(points[2],points[3]);
    if(!(bone>=2&&ref>=2)) throw Error('Разнесите точки дальше друг от друга');
    return mm*bone/ref;
  }
  return {fit,evaluate,radius,measure,mean};
})();
if(typeof module!=='undefined') module.exports=Evolution;
