'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const canvas = $('photo'), ctx = canvas.getContext('2d');
  const labels = {
    tibia_r:'Правая большеберцовая кость',shank:'Сегмент от колена до голеностопа',
    thigh:'Сегмент от тазобедренного сустава до колена',hip_width:'Расстояние между центрами ТБС',
    pelvis_width:'Ширина таза',femur_l:'Левая бедренная кость',tibia_l:'Левая большеберцовая кость',
    fibula_r:'Правая малоберцовая кость',calcaneus_r:'Правая пяточная кость',
    talus_r:'Правая таранная кость',patella_r:'Правый надколенник'
  };
  const nf = new Intl.NumberFormat('ru',{maximumFractionDigits:1,minimumFractionDigits:1});
  let scene;
  try { scene = EvolutionScene($('viewport')); } catch (error) {
    console.warn(error);
    $('webgl-message').hidden = false;
  }
  const source = document.createElement('canvas'), calibrated = [[357.5,530.5],[357.5,690.5]];
  const pixels = source.getContext('2d',{willReadFrequently:true});
  const shade = document.createElement('canvas');
  let raster, obs, result, truth, points=[], mapping, marking=false, generation=0;
  let playing=false, phase=0, moved=false, previous=0;

  function option(selector,value,label) {
    selector.add(new Option(label,value));
  }
  option($('example'),'','Выбрать образец ICL');
  for (const id of Object.keys(studyImages)) option($('example'),id,id);

  function drawPhoto() {
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if (!w || !h) return;
    const dpr=Math.min(window.devicePixelRatio || 1,2);
    canvas.width=Math.round(w*dpr); canvas.height=Math.round(h*dpr);
    ctx.scale(dpr,dpr);
    if (!raster) return;
    const fit=Math.min(w/raster.width,h/raster.height);
    const rw=raster.width*fit,rh=raster.height*fit,x=(w-rw)/2,y=(h-rh)/2;
    mapping = {fit,x,y};
    ctx.drawImage(source,x,y,rw,rh);
    if (obs && $('overlay').checked) ctx.drawImage(shade,x,y,rw,rh);
    const xy = ([px,py]) => [x+px*fit,y+py*fit];
    if (points.length===2) {
      ctx.strokeStyle='#ffc67f';ctx.lineWidth=2;
      ctx.beginPath();ctx.moveTo(...xy(points[0]));ctx.lineTo(...xy(points[1]));ctx.stroke();
    }
    for (const p of points) {
      ctx.beginPath(); ctx.arc(...xy(p),5,0,Math.PI*2);
      ctx.fillStyle='#ffc67f';ctx.fill();ctx.strokeStyle='#281d13';ctx.stroke();
    }
  }
  new ResizeObserver(drawPhoto).observe(canvas);

  function drawMask() {
    shade.width=raster.width; shade.height=raster.height;
    const maskContext=shade.getContext('2d');
    const image=maskContext.createImageData(shade.width,shade.height);
    for(let i=0;i<obs.mask.length;i++) if(obs.mask[i]) image.data.set([102,239,197,72],4*i);
    maskContext.putImageData(image,0,0);
    const [a,b]=obs.axis;
    maskContext.strokeStyle='#9ee3c9'; maskContext.lineWidth=2;
    maskContext.beginPath();maskContext.moveTo(...a);maskContext.lineTo(...b);maskContext.stroke();
  }
  function measureScale() {
    if(points.length!==2) return null;
    const dist=Math.hypot(points[0][0]-points[1][0],points[0][1]-points[1][1]);
    const field=$('length'), mm=field.valueAsNumber;
    if(!field.validity.valid || !(mm>0) || dist<4) throw Error('Укажите расстояние и отметьте две отдельные точки линейки.');
    return mm/dist;
  }
  function segment(resetObject=false) {
    if(!raster) return;
    try {
      const selected=resetObject ? 0 : Number($('object').value||0);
      const threshold=$('threshold').valueAsNumber;
      const options={threshold:Number.isNaN(threshold) ? null : threshold};
      const first=FemurMask.extract(raster,options);
      const index=Math.min(selected,first.candidates.length-1);
      obs=index===0 ? first : FemurMask.extract(raster,{...options,index});
      $('object').replaceChildren();
      obs.candidates.forEach((box,i)=>option($('object'),i,`Кость ${i+1}`));
      $('object').value=String(index);
      $('object-label').hidden=obs.candidates.length===1;
      drawMask();
      calculate(false);
    } catch (error) {
      obs=null; invalidate(error.message);
    }
    drawPhoto();
  }
  function invalidate(message) {
    result=null;
    $('results').replaceChildren();
    $('comparison').textContent='';
    $('prediction-note').textContent='';
    $('sensitivity').textContent='';
    $('status').textContent=message;
    $('json').disabled=$('obj').disabled=true;
    $('motion').hidden=true;
    $('scene-note').textContent='';
    scene?.clear();
    stop();
  }
  function calculate(resetCamera=false) {
    if(!obs) return;
    try {
      const mmPerPixel=measureScale();
      const options={method:$('method').value,variant:$('variant').value,flipX:$('flip-x').checked,flipY:$('flip-y').checked};
      const next=EvolutionInference.infer(femurAtlas,obs,mmPerPixel,options);
      if(next.height!==null && (next.height < next.range[0]*.85 || next.height > next.range[1]*1.15))
        throw Error('Высота сильно выходит за диапазон атласа. Проверьте линейку или снимите масштаб.');
      if(Object.values(next.selected).some(x=>!Number.isFinite(x)||x<=0))
        throw Error('Модель дала недопустимые размеры. Проверьте контур и масштаб.');
      const sameReference=truth && points.length===2 && points.every((p,i)=>p.every((x,j)=>x===calibrated[i][j]))
        && $('length').valueAsNumber===100 && !$('flip-x').checked && !$('flip-y').checked && $('threshold').value==='';
      const firstResult=!result;
      result=next;
      scene?.set(result,sameReference ? truth.mesh : null);
      $('view').options[2].disabled=!sameReference;
      if(!sameReference && $('view').value==='compare') $('view').value='bone';
      show(resetCamera||firstResult);
      report(mmPerPixel,sameReference,options);
    } catch (error) { invalidate(error.message); }
  }
  function report(scale,reference,options) {
    const im=result.height!==null;
    const fmt=v=>nf.format(im ? v : 100*v);
    const unit=im ? 'мм' : '%';
    const rows=Object.entries(labels).map(([id,label])=>{
      const row=document.createElement('tr');
      const [lo,,,hi]=result.ranges[id];
      for (const value of [label,`${fmt(result.values[id])} ${unit}`,`${fmt(lo)}–${fmt(hi)} ${unit}`,`${fmt(result.selected[id])} ${unit}`]) {
        row.insertCell().textContent=value;
      }
      return row;
    });
    $('results').replaceChildren(...rows);
    const guess=result.values.tibia_r;
    $('comparison').textContent=reference
      ? `Большеберцовая кость · прогноз ${fmt(guess)} мм · эталон ${fmt(truth.tibia)} мм · ошибка ${fmt(Math.abs(guess-truth.tibia))} мм`
      : `Большеберцовая кость · прогноз ${fmt(guess)} ${unit}`;
    $('prediction-note').textContent=im
      ? `Высота силуэта ${fmt(result.height)} мм. Интервалы отражают ошибки модели на обучающей группе.`
      : 'Размеры приведены в процентах от высоты силуэта. Интервалы отражают ошибки модели на обучающей группе.';
    $('calibration').textContent=im
      ? `Калибровка ${new Intl.NumberFormat('ru',{maximumFractionDigits:4}).format(scale)} мм/пиксель.`
      : 'Без линейки доступны относительные размеры.';
    $('status').textContent=[
      result.extrapolated && 'Высота за пределами обучающего диапазона.',
      result.choice.outside && 'Контур отличается от обучающих примеров. Проверьте ракурс и маску.',
      result.choice.margin<.1 && 'Ориентация неоднозначна. Проверьте положение головки.',
    ].filter(Boolean).join(' ');
    $('sensitivity').textContent='';
    if(im) {
      const values=[.95,1.05].map(f=>EvolutionInference.infer(femurAtlas,obs,scale*f,options).values.tibia_r);
      $('sensitivity').textContent=`При изменении масштаба на ±5% прогноз длины большеберцовой меняется до ${fmt(values[0])}–${fmt(values[1])} мм.`;
    }
    $('json').disabled=$('obj').disabled=false;
  }
  function show(reset=true) {
    if(!result) return;
    const mode=$('view').value;
    if(mode!=='body') stop();
    scene?.show(mode,reset);
    scene?.frame(phase,moved);
    $('motion').hidden=!scene || mode!=='body';
    $('scene-note').textContent=mode==='body'
      ? 'Зелёная кость восстановлена по силуэту. Левая бедренная зеркальна. Остальные части взяты из шаблона, размеры таза и голени адаптированы. Пуск включает перенос среднего цикла ходьбы девяти человек.'
      : mode==='compare' ? 'Зелёная поверхность — оценка глубины по силуэту. Янтарная — упрощённая сетка МРТ в совмещённых осях.'
      : 'Зелёная поверхность совмещена с видимым контуром; глубина оценена по атласу.';
  }
  function stop() {
    playing=false;
    $('play').textContent='Пуск';
  }
  function frame(t) {
    phase=t;
    $('phase').value=Math.round(t*1000);
    $('phase-label').textContent=`${Math.round(t*100)}%`;
    scene?.frame(t,moved);
  }
  let framePending=false;
  $('play').onclick=()=>{
    if(playing) return stop();
    playing=moved=true;previous=0;
    $('play').textContent='Пауза';
    if(!framePending){
      framePending=true;
      const loop=now=>{
        if(!playing){framePending=false;return;}
        if(previous) frame((phase+Math.min(now-previous,80)/(1000*walkCycle.seconds))%1);
        previous=now;
        requestAnimationFrame(loop);
      };
      requestAnimationFrame(loop);
    }
  };
  $('phase').oninput=()=>{stop(); moved=true; frame(Number($('phase').value)/1000);};
  $('view').onchange=()=>show();
  for(const name of ['front','side','oblique']) $(name).onclick=()=>scene?.orient(name);

  async function load(url,type) {
    const current=++generation;
    raster=obs=null;
    invalidate('Читаю изображение…');
    drawPhoto();
    try {
      const img=new Image();
      img.src=url;
      await img.decode();
      if(current!==generation)return;
      const factor=Math.min(1,1400/Math.max(img.naturalWidth,img.naturalHeight));
      source.width=Math.round(img.naturalWidth*factor);
      source.height=Math.round(img.naturalHeight*factor);
      pixels.fillStyle='#f0f0f0'; pixels.fillRect(0,0,source.width,source.height);
      pixels.drawImage(img,0,0,source.width,source.height);
      raster=pixels.getImageData(0,0,source.width,source.height);
      truth=studyTruth[type]||null;
      points=truth ? calibrated.slice() : [];
      marking=moved=false;
      frame(0);
      $('length').value='100';
      $('threshold').value='';
      $('flip-x').checked=$('flip-y').checked=false;
      $('ruler').textContent='Отметить две точки';
      $('photo-note').textContent=truth ? `${type} · передняя цифровая проекция МРТ. Линейка 100 мм.`
        : type==='real' ? 'Фото Карлова университета. Масштаб неизвестен. Выберите кость из списка.'
        : 'Для масштаба отметьте две точки линейки в плоскости кости.';
      $('calibration').textContent='';
      segment(true);
    } catch(error) {
      if(current===generation)invalidate('Изображение не открылось. Попробуйте JPG, PNG или WebP.');
    }
  }
  $('file').onchange=async e=>{
    const file=e.target.files[0];
    if(!file)return;
    $('example').value='';
    const uri=URL.createObjectURL(file);
    try { await load(uri,'user'); } finally { URL.revokeObjectURL(uri);e.target.value=''; }
  };
  $('example').onchange=()=>{
    const id=$('example').value;
    if(id) load(studyImages[id],id);
  };
  $('real').onclick=()=>{$('example').value='';load(demoImage,'real');};
  $('object').onchange=()=>segment();
  $('threshold').onchange=()=>segment();
  for(const id of ['method','variant','flip-x','flip-y','length']) $(id).onchange=()=>calculate();
  $('overlay').onchange=drawPhoto;
  $('ruler').onclick=()=>{
    if(!raster)return;
    marking=true;points=[];
    $('ruler').textContent='Выберите первую точку';
    calculate(); drawPhoto();
  };
  $('clear-scale').onclick=()=>{
    marking=false;points=[];$('ruler').textContent='Отметить две точки';
    calculate(); drawPhoto();
  };
  canvas.onclick=e=>{
    if(!marking||!raster)return;
    const box=canvas.getBoundingClientRect();
    const x=(e.clientX-box.left-mapping.x)/mapping.fit,y=(e.clientY-box.top-mapping.y)/mapping.fit;
    if(x<0||y<0||x>=raster.width||y>=raster.height)return;
    points.push([x,y]);
    marking=points.length<2;
    $('ruler').textContent=marking ? 'Выберите вторую точку' : 'Отметить две точки';
    calculate();drawPhoto();
  };
  function download(name,content) {
    const uri=URL.createObjectURL(new Blob([content],{type:'text/plain;charset=utf-8'}));
    const a=document.createElement('a');a.href=uri;a.download=name;a.click();
    setTimeout(()=>URL.revokeObjectURL(uri),1000);
  }
  $('obj').onclick=()=>{
    if(!result)return;
    const scale=result.height??1;
    download('femur.obj',[
      `# Femur estimate, units: ${result.height===null ? 'projection height' : 'mm'}`,
      '# Adapted from Fischer VSD; CC BY-NC-SA 4.0; https://doi.org/10.5281/zenodo.8316730',
      ...result.shape.vertices.map(p=>'v '+p.map(x=>(x*scale).toFixed(7)).join(' ')),
      ...result.shape.triangles.map(p=>'f '+p.map(i=>i+1).join(' '))
    ].join('\n')+'\n');
  };
  $('json').onclick=()=>{
    if(!result)return;
    const {height,method,values,ranges,selected,n,extrapolated}=result;
    download('evolution.json',JSON.stringify({height,units:height===null?'projection_height':'mm',method,
      values,ranges,selected,n,extrapolated,source:femurAtlas.source},null,2));
  };
  $('example').value='C09';
  load(studyImages.C09,'C09');
})();
