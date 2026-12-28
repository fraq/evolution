'use strict';
const assert=require('node:assert/strict'), fs=require('node:fs'),vm=require('node:vm');
const E=require('./model'), report=require('./benchmark.json');
const rows=report.folds.map(({id,x,y})=>({id,x,y}));
const near=(x,y)=>assert(Math.abs(x-y)<1e-7,x+' != '+y);
assert.equal(rows.length,19);
assert.deepEqual(E.evaluate(rows).folds,report.folds);
near(report.stats.mean.mae,15.6081871345);
near(report.stats.ratio.mae,7.19987863);
near(report.stats.linear.mae,7.50503324);
for(const [i,r] of rows.entries()){
  const modified=rows.map((row,j)=>i===j?{...row,y:999}:row);
  const a=report.folds[i],b=E.evaluate(modified).folds[i];
  for(const key of ['mean','ratio','linear','half'])near(a[key],b[key]);
  near(E.measure([{x:0,y:0},{x:0,y:r.x*1.6},{x:15,y:15},{x:111,y:143}],100),r.x);
}
assert.throws(()=>E.measure(Array(4).fill({x:1,y:1}),100));
assert.throws(()=>E.evaluate(rows.concat(rows[0])));
console.log('PASS 19 held-out subjects, no target leakage, scale geometry, invalid inputs');
const w={};vm.runInNewContext(fs.readFileSync('motion.js','utf8'),{window:w});
for(const r of rows)for(let k=0;k<=100;k++){
  const {hip,knee,ankle}=w.legPose(r.x,r.y,k/100);
  near(Math.hypot(hip.x-knee.x,hip.y-knee.y),r.x);
  near(Math.hypot(ankle.x-knee.x,ankle.y-knee.y),r.y);
}
console.log('PASS lengths in 1919 poses');
