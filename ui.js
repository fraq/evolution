'use strict';
const $=id=>document.getElementById(id), E=Evolution, report=E.evaluate(sample);
const fmt=x=>x.toFixed(1).replace('.',','), mm=x=>fmt(x)+' мм';
const p=$('photo'), c=p.getContext('2d'), selector=$('example');
let pts=[],img=null,selected=0,pose=null,playing=false,loadId=0;
function table(id,rows){
  $(id).innerHTML=rows.map(row=>'<tr>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('');
}
table('metrics',Object.entries(report.stats).map(([k,s])=>[{mean:'Среднее',ratio:'Пропорция',linear:'Регрессия'}[k],fmt(s.mae),fmt(s.rmse),fmt(s.max)]));
table('all',report.folds.map(r=>[r.id,r.x,r.y,fmt(r.linear),fmt(r.linear-r.y)]));
$('coverage').textContent='Диапазон вокруг прогноза строим по 90-му процентилю абсолютных ошибок внутри обучающей группы. В него попали '+report.covered+' из 19 скрытых значений. Ошибка фотосъёмки сюда не входит.';
selector.add(new Option('Примеры…',''));sample.forEach((r,i)=>selector.add(new Option('Тест '+r.id,i)));
function example(i){
  ++loadId;img?.close();img=null;selected=i;selector.value=i;$('mm').value=100;$('scaled').checked=true;
  const x=sample[i].x*1.6;
  pts=[{x:90,y:256},{x:90+x,y:256},{x:90,y:482},{x:250,y:482}];update();
}
selector.onchange=()=>{if(selector.value!=='')example(+selector.value);else selector.value=selected??''};
function draw(){
  c.clearRect(0,0,p.width,p.height);
  if(img){
    const s=Math.min(p.width/img.width,p.height/img.height), w=s*img.width,h=s*img.height;
    c.drawImage(img,(p.width-w)/2,(p.height-h)/2,w,h);
  }else{
    c.save();c.translate(90,256);c.scale(sample[selected].x*1.6/700,1);
    const bone=new Path2D('M0 0 C0 -39 46 -53 71 -23 Q98 -34 91 -85 C91 -126 160 -114 162 -59 C168 -15 233 -13 329 -9 C440 -4 558 -7 605 -40 C661 -85 704 -72 699 -28 Q700 -6 700 0 C700 87 652 85 610 55 C557 18 250 40 170 33 Q100 28 72 22 C40 57 0 42 0 0Z');
    const g=c.createLinearGradient(0,-60,0,66);g.addColorStop(0,'#ba9063');g.addColorStop(.52,'#fff6d8');g.addColorStop(1,'#b98d5d');c.fillStyle=g;c.fill(bone);c.strokeStyle='#815d36';c.lineWidth=2;c.stroke(bone);c.restore();
    c.fillStyle='#153237';c.font='23px system-ui';c.fillText('СХЕМА   /   '+sample[selected].id,42,50);
    c.fillRect(90,481,160,3);for(let i=0;i<=10;i++)c.fillRect(90+16*i,482,2,i%5?12:25);
    c.fillText('100 мм',130,545);
  }
  pts.forEach(({x,y},i)=>{
    const ink=i<2?'#b64609':'#00796f';
    if(i%2){c.beginPath();c.moveTo(pts[i-1].x,pts[i-1].y);c.lineTo(x,y);c.strokeStyle=ink;c.lineWidth=4;c.stroke()}
    c.fillStyle=ink;c.strokeStyle='white';c.lineWidth=3;c.beginPath();c.arc(x,y,10,0,Math.PI*2);c.fill();c.stroke();
  });
}
function frame(){
  if(pose)window.drawMotion($('motion'),...pose,+$('phase').value/1000);
  else $('motion').getContext('2d').clearRect(0,0,800,920);
  $('phase').disabled=$('play').disabled=!pose;
}
function stop(){playing=false;$('play').textContent='Пуск'}
function update(){
  const scale=$('scaled').checked;
  $('mm').disabled=!scale;$('undo').disabled=!pts.length;
  $('origin').textContent=img?'Пользовательское фото · ручная разметка':'Контрольная схема по табличной длине. Это не фотография.';
  $('instructions').textContent=['1 · Отметьте край головки бедренной кости.','2 · Отметьте дальний край мыщелка для максимальной длины.','3/4 · Отметьте начало отрезка линейки.','4/4 · Отметьте конец отрезка линейки.','Проверьте длину эталона и положение точек.'][!scale&&pts.length>=2?4:pts.length];
  draw();pose=null;stop();
  for(const id of ['range','alternate','warn','modelNote'])$(id).textContent='';
  $('observed').textContent=$('estimate').textContent='—';$('check').hidden=true;
  if(pts.length<2){frame();return}
  const train=sample.filter((_,i)=>i!==selected),m=E.fit(train);
  if(!scale){
    const d=Math.hypot(pts[0].x-pts[1].x,pts[0].y-pts[1].y);
    if(d<2){$('warn').textContent='Разнесите точки.';frame();return}
    $('observed').textContent=fmt(d)+' пикс. холста';
    $('estimate').textContent=fmt(100*m.ratio(1))+' %';
    $('range').textContent='От длины бедренной кости. Это средняя пропорция группы. Без масштаба размер в мм неизвестен.';
    pose=[1,m.ratio(1)];frame();return;
  }
  if(pts.length<4){frame();return}
  let x;
  try{x=E.measure(pts,+$('mm').value)}catch(err){$('warn').textContent=err.message;frame();return}
  $('observed').textContent=mm(x);
  const a=Math.min(...train.map(r=>r.x)),b=Math.max(...train.map(r=>r.x));
  if(x<a-0.01||x>b+0.01){
    $('warn').textContent='Вне обучающего диапазона '+a+'–'+b+' мм. '+(img?'Прогноз отключён. Проверьте разметку и масштаб.':'Экстраполяция для контрольного примера.');
    if(img){frame();return}
  }
  const y=m.linear(x), delta=E.radius(train);
  if(y<=delta){frame();return}
  $('estimate').textContent=mm(y);$('range').textContent='Ориентир '+fmt(y-delta)+'–'+mm(y+delta);
  $('alternate').textContent='По пропорции ≈ '+mm(m.ratio(x));
  $('modelNote').textContent='В обучении '+train.length+' человек. При изменении измерения бедра на 1 мм прогноз меняется на '+mm(m.slope)+'.';
  if(!img){
    const r=sample[selected];$('check').hidden=false;
    $('check').textContent='Образец '+r.id+' исключён из обучения. Измерено '+r.y+' мм. Абсолютная ошибка регрессии '+mm(Math.abs(y-r.y))+'.';
  }
  pose=[x,y];frame();
}
$('scaled').onchange=()=>{pts=pts.slice(0,2);update()};$('mm').oninput=update;
$('undo').onclick=()=>{pts.pop();update()};$('reset').onclick=()=>{pts=[];update()};
p.onclick=e=>{
  if(pts.length>=($('scaled').checked?4:2))return;
  const r=p.getBoundingClientRect();pts.push({x:(e.clientX-r.left)*p.width/r.width,y:(e.clientY-r.top)*p.height/r.height});update();
};
$('upload').onclick=()=>$('file').click();
$('file').onchange=async e=>{
  const file=e.target.files[0];if(!file)return;e.target.value='';
  const version=++loadId;
  try{
    if(!['image/jpeg','image/webp','image/png'].includes(file.type))throw Error();
    const bitmap=await createImageBitmap(file);
    if(loadId!==version){bitmap.close();return}
    img?.close();img=bitmap;selected=null;selector.value='';pts=[];update();
  }catch{if(loadId===version)$('warn').textContent='Не удалось открыть фото. Выберите JPEG, PNG или WebP.'}
};
$('phase').oninput=frame;
let last=0,raf;
function tick(now){
  if(!playing)return;
  $('phase').value=(+$('phase').value+Math.round((now-last)/1.6))%1000;last=now;frame();raf=requestAnimationFrame(tick);
}
$('play').onclick=()=>{cancelAnimationFrame(raf);if(playing)return stop();playing=true;$('play').textContent='Пауза';last=performance.now();raf=requestAnimationFrame(tick)};
example(0);
