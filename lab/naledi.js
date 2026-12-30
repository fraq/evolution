'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const thigh = $('thigh'), phaseInput = $('phase'), play = $('play');
  let scene;
  try { scene=EvolutionScene($('viewport')); } catch(error) {
    console.warn(error);
    $('webgl-message').hidden=false;
    for(const id of ['front','side','oblique','play','stand','phase','thigh']) $(id).disabled=true;
    return;
  }
  let phase=0, moving=false, playing=false, previous=0, timer=0;
  function draw() {
    phaseInput.value=Math.round(phase*1000);
    $('phase-label').textContent=Math.round(phase*100)+'%';
    scene.frame(phase,moving);
  }
  function dimensions(reset) {
    const mm=thigh.valueAsNumber;
    $('thigh-label').textContent=mm+' мм';
    scene.setTemplate({hip:.135,thigh:mm/1000,shank:.320,scale:.83});
    scene.show('body',reset);
    draw();
  }
  function pause() {
    playing=false;
    cancelAnimationFrame(timer);
    play.textContent='Пуск';
  }
  function tick(now) {
    if(!playing) return;
    if(previous) phase=(phase+Math.min(now-previous,80)/(1000*walkCycle.seconds))%1;
    previous=now;
    draw();
    timer=requestAnimationFrame(tick);
  }
  play.onclick=()=>{
    if(playing) return pause();
    moving=playing=true;
    previous=0;
    play.textContent='Пауза';
    timer=requestAnimationFrame(tick);
  };
  $('stand').onclick=()=>{pause(); moving=false; phase=0; draw();};
  phaseInput.oninput=()=>{pause(); moving=true; phase=phaseInput.valueAsNumber/1000; draw();};
  thigh.oninput=()=>dimensions(false);
  for(const name of ['front','side','oblique']) $(name).onclick=()=>scene.orient(name);
  dimensions(true);
})();
