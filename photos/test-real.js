'use strict';
// RGBA pixels from the two public photographs. Reference polygons are never inputs to extract().
const {readFileSync}=require('node:fs');
const {extract,rasterizePolygon}=require('./segment');
const ref=require('./reference.json');
const assert=require('node:assert/strict');

function evaluate(key, data) {
  const width=1000, {height,top,bottom}=ref[key];
  const image={width,height,data};
  const measures=[];
  for(const index of [0,1]){
    const result=extract(image,{index});
    assert.equal(result.candidates.length,2);
    const {mask,axis}=result;
    const label=result.candidates[index][1] < ref[key].split ? 'top':'bottom';
    const target=rasterizePolygon(label==='top'?top:bottom,width,height);
    let common=0,either=0;
    for(let i=0;i<mask.length;i++){
      common+=mask[i]&target[i];
      either+=mask[i]|target[i];
    }
    measures.push({key,label,iou:common/either,heightPx:result.heightPx,
      headAtRight:axis[0][0]>axis[1][0],flags:result.flags});
  }
  assert.notEqual(measures[0].label,measures[1].label);
  return measures;
}

if(require.main===module){
  const cases=['front','back'].flatMap(key=>evaluate(key,readFileSync('.local/'+key+'.rgba')));
  console.log(JSON.stringify(cases,null,2));
  for (const c of cases) assert(c.iou>.90&&c.headAtRight);
}
