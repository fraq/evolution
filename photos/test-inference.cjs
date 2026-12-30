'use strict';
const assert=require('node:assert/strict');
const {infer}=require('../lab/inference.js');
global.window={};
require('../lab/atlas.js');
const atlas=window.femurAtlas;
const scores=require('./scores.json');
const {records}=atlas;
for(const r of records){
  const front=Array.from({length:80},(_,i)=>r.profile.slice(2*i,2*i+2));
  const obs={front,heightPx:1};
  const known=infer(atlas,obs,r.height,{exclude:r.id});
  const ref=scores.scores.find(s=>r.id===s.id);
  assert.equal(known.n,19);
  assert(Math.abs(known.values.tibia_r-ref.tibia.contour.point)<.001);
  assert(Math.abs(known.ranges.tibia_r[0]-ref.tibia.contour.lo90)<.001);
  const linear=infer(atlas,obs,r.height,{exclude:r.id,method:'linear'});
  assert(Math.abs(linear.values.tibia_r-ref.tibia.linear.point)<.001);
  const relative=infer(atlas,obs,null,{exclude:r.id});
  assert.equal(relative.height,null);
  assert(relative.values.tibia_r>0.6&&relative.values.tibia_r<1);
  // Rigid in-plane reversal and raster magnification leave geometric predictions unchanged.
  const second=infer(atlas,{front:front.map(([l,h])=>[-h*2,-l*2]).reverse(),heightPx:2},r.height/2,{exclude:r.id});
  assert(Math.abs(known.values.tibia_r-second.values.tibia_r)<1e-6);
  assert(known.shape.vertices.flat().every(Number.isFinite));
  const edges=new Map();
  for(const [a,b,c] of known.shape.triangles){
    for(const [v,w] of [[a,b],[b,c],[c,a]]){
      const k=Math.min(v,w)*10000+Math.max(v,w);
      edges.set(k,(edges.get(k)||0)+(v<w?1:-1));
    }
  }
  assert([...edges.values()].every(s=>s===0));
  assert.equal(edges.size*2,known.shape.triangles.length*3);
}
console.log('PASS 20 out-of-fold predictions, intervals, orientations, topology');
