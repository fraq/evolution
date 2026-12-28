'use strict';
const fs=require('node:fs'), E=require('./model');
const lines=fs.readFileSync('paired.csv','utf8').trim().split(/\r?\n/);
if(lines.shift()!=='id,femur_mm,tibia_mm') throw Error('CSV schema');
const rows=lines.map(line=>{const [id,x,y]=line.split(',');return {id,x:+x,y:+y}});
const r=E.evaluate(rows);
const m=E.fit(rows);
const sensitivity=[-10,-5,-2,0,2,5,10].map(percent=>({
  percent,mae:E.mean(rows.map(({x,y},i)=>Math.abs(E.fit(rows.filter((_,j)=>i!==j)).linear(x*(1+percent/100))-y)))
}));
const report={...r,sensitivity,slope:m.slope,intercept:m.intercept,radius:E.radius(rows)};
fs.writeFileSync('benchmark.json',JSON.stringify(report,null,2)+'\n');
fs.writeFileSync('sample.js','const sample = '+JSON.stringify(rows,null,2)+';\n');
console.table(r.stats); console.table(sensitivity); console.log(r.covered,rows.length,m.slope,m.intercept,report.radius,r.folds[0]);
// Train on one recorded sex group and test on the other, to expose sensitivity to composition.
const transfer=['M','F'].map(group=>{
  const train=rows.filter(r=>!r.id.startsWith(group)),test=rows.filter(r=>r.id.startsWith(group)),model=E.fit(train);
  return {test:group,n:test.length,...Object.fromEntries(['mean','ratio','linear'].map(k=>[k,E.mean(test.map(({x,y})=>Math.abs(model[k](x)-y)))]))};
});
fs.writeFileSync('transfer.json',JSON.stringify(transfer,null,2)+'\n');
console.table(transfer);
