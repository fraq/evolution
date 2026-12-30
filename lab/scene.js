'use strict';
window.EvolutionScene = function (host) {
  const T = THREE;
  const vec = a => new T.Vector3(...a);
  const fromMarker = ([f,l,u]) => vec([l,u,f]);
  function decode(data, signed) {
    const raw = atob(data);
    const bytes = Uint8Array.from(raw, c => c.charCodeAt(0));
    const view = new DataView(bytes.buffer);
    return Array.from({length:bytes.length / 2}, (_, i) =>
      signed ? view.getInt16(i*2,true) / 10000 : view.getUint16(i*2,true));
  }
  function mesh(positions, indices, color, translucent = false) {
    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position', new T.Float32BufferAttribute(positions,3));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    return new T.Mesh(geometry, new T.MeshStandardMaterial({
      color, side:T.DoubleSide, roughness:.74, transparent:translucent,
      opacity:translucent ? .38 : 1, depthWrite:!translucent
    }));
  }
  function unpack(data, color, translucent) {
    return mesh(decode(data[0],true), decode(data[1],false), color, translucent);
  }
  const renderer = new T.WebGLRenderer({antialias:true});
  renderer.setPixelRatio(Math.min(2,window.devicePixelRatio || 1));
  renderer.domElement.setAttribute('aria-label','Интерактивная трёхмерная модель');
  host.append(renderer.domElement);
  const scene = new T.Scene();
  scene.background = new T.Color('#101718');
  const camera = new T.OrthographicCamera(-1,1,1,-1,.01,25);
  const controls = new T.OrbitControls(camera,renderer.domElement);
  controls.enablePan = false;
  controls.minZoom = .7;
  controls.maxZoom = 5;
  const stand = new T.Group(), evidence = new T.Group();
  const floor = new T.GridHelper(3,30,0x405554,0x233434);
  scene.add(stand,evidence,floor,new T.HemisphereLight(0xfff3d9,0x647d92,2.1));
  for (const [xyz,color,intensity] of [[[2,3,4],0xffe6c6,2],[[-3,1,-2],0x87e9dc,1.1]]) {
    const light = new T.DirectionalLight(color,intensity);
    light.position.copy(vec(xyz));
    scene.add(light);
  }
  const anchor = Object.fromEntries(Object.entries(bodyTemplate.points).map(([k,v])=>[k,vec(v)]));
  const parts = {};
  const defaultShankColor=0xdbc9a0;
  const color = key => /^(pelvis|shank)/.test(key) ? 0xdbc9a0 : 0xabb9b8;
  for (const [key,data] of Object.entries(bodyTemplate.parts)) {
    parts[key] = unpack(data,color(key));
    stand.add(parts[key]);
  }
  let thighMeshes = [], scale = 1, lengths, mode = 'body', halfHeight = 1;
  function render() { renderer.render(scene,camera); }
  function resize() {
    const w=host.clientWidth,h=host.clientHeight;
    if (!w || !h) return;
    const aspect=w/h, halfWidth=Math.max(.44,halfHeight*aspect);
    const vertical=halfWidth/aspect;
    Object.assign(camera,{left:-halfWidth,right:halfWidth,top:vertical,bottom:-vertical});
    camera.updateProjectionMatrix();
    renderer.setSize(w,h,false);
    render();
  }
  new ResizeObserver(resize).observe(host);
  controls.addEventListener('change',render);
  function orient(direction) {
    const angles={front:[0,0,1],side:[-1,0,0],oblique:[-.83,.17,1]};
    camera.position.copy(controls.target).addScaledVector(vec(angles[direction]),3);
    camera.zoom=1;
    camera.updateProjectionMatrix();
    controls.update();
    render();
  }
  function place(object, origin, target, rotation, size) {
    object.quaternion.copy(rotation);
    object.scale.copy(size);
    object.position.copy(target).sub(origin.clone().multiply(size).applyQuaternion(rotation));
  }
  const neutral = new T.Quaternion(), down = vec([0,-1,0]), forward=vec([0,0,1]);
  const uniform = s => vec([s,s,s]);
  const direction = (start,end) => end.clone().sub(start).normalize();
  function sample(series, t) {
    const n=series.length,i=Math.floor(t*n),f=t*n-i;
    return fromMarker(series[i%n]).lerp(fromMarker(series[(i+1)%n]),f);
  }
  function frame(t, moving) {
    if (!lengths || mode!=='body') return;
    const pelvis = moving ? sample(walkCycle.pelvis,t).multiplyScalar(scale) : vec([0,0,0]);
    place(parts.torso,vec([0,0,0]),pelvis,neutral,uniform(scale));
    place(parts.pelvis,vec([0,0,0]),pelvis,neutral,vec([lengths.hip/.1545,scale,scale]));
    for (const [i,side] of ['r','l'].entries()) {
      const motion=walkCycle[i ? 'left' : 'right'];
      const hip = pelvis.clone().add(vec([(i ? 1 : -1)*lengths.hip/2,0,0]));
      const u = moving ? direction(sample(motion.hip,t),sample(motion.knee,t)) : down;
      const v = moving ? direction(sample(motion.knee,t),sample(motion.ankle,t)) : down;
      const knee=hip.clone().addScaledVector(u,lengths.thigh);
      const ankle=knee.clone().addScaledVector(v,lengths.shank);
      const leg=thighMeshes[i];
      const q = new T.Quaternion().setFromUnitVectors(leg.axis,u);
      place(leg.object,leg.hip,hip,q,uniform(lengths.thigh/leg.length));
      const restShank=direction(anchor['knee_'+side],anchor['ankle_'+side]);
      const r=new T.Quaternion().setFromUnitVectors(restShank,v);
      const rThigh=new T.Quaternion().setFromUnitVectors(down,u);
      place(parts['shank_'+side],anchor['knee_'+side],knee,r,
        uniform(lengths.shank/anchor['knee_'+side].distanceTo(anchor['ankle_'+side])));
      place(parts['patella_'+side],anchor['knee_'+side],knee,rThigh,uniform(scale));
      const foot=moving ? direction(sample(motion.heel_marker,t),sample(motion.foot_distal,t)) : forward;
      const footRotation=new T.Quaternion().setFromUnitVectors(forward,foot);
      place(parts['foot_'+side],anchor['ankle_'+side],ankle,footRotation,uniform(scale));
      const shoulder=anchor['shoulder_'+side].clone().multiplyScalar(scale).add(pelvis);
      const swing=moving ? new T.Quaternion().setFromAxisAngle(vec([1,0,0]),u.z*.49) : neutral;
      const elbow=anchor['elbow_'+side].clone().sub(anchor['shoulder_'+side]).multiplyScalar(scale).applyQuaternion(swing).add(shoulder);
      place(parts['arm_'+side],anchor['shoulder_'+side],shoulder,swing,uniform(scale));
      place(parts['forearm_'+side],anchor['elbow_'+side],elbow,swing,uniform(scale));
    }
    render();
  }
  function remove(parent, object) {
    parent.remove(object);
    object.geometry.dispose();
    object.material.dispose();
  }
  function setTemplate(dimensions) {
    for (const [i,side] of ['r','l'].entries()) {
      if(thighMeshes[i]) continue;
      const object=unpack(bodyTemplate.femora[side],0xabb9b8);
      const hip=anchor['hip_'+side],knee=anchor['knee_'+side];
      stand.add(object);
      thighMeshes.push({object,hip,axis:direction(hip,knee),length:hip.distanceTo(knee)});
    }
    lengths=dimensions;
    scale=dimensions.scale;
    for(const side of ['r','l']) parts['shank_'+side].material.color.setHex(0x74c9b2);
  }
  function set(result, reference) {
    for (const item of thighMeshes) remove(stand,item.object);
    while(evidence.children.length)remove(evidence,evidence.children[0]);
    for(const side of ['r','l']) parts['shank_'+side].material.color.setHex(defaultShankColor);
    const metres = result.height === null ? .44 : result.height / 1000;
    const measure = name => result.selected[name] * (result.height === null ? metres : .001);
    lengths = {hip:measure('hip_width'), thigh:measure('thigh'),shank:measure('shank')};
    scale=metres/.44;
    const {vertices,triangles,hip,knee}=result.shape;
    thighMeshes = [1,-1].map((sign,i)=>{
      const orient = ([x,y,z]) => [sign*x*metres,y*metres,z*metres];
      const indices = sign===1 ? triangles.flat() : triangles.flatMap(([a,b,c])=>[a,c,b]);
      const object=mesh(vertices.flatMap(orient),indices,i===0 ? 0x83dbc0 : 0xdbc9a0);
      stand.add(object);
      const h=vec(orient(hip)), k=vec(orient(knee));
      return {object,hip:h,axis:direction(h,k),length:h.distanceTo(k)};
    });
    evidence.add(mesh(vertices.flatMap(p=>p.map(x=>x*metres)),triangles.flat(),0x83dbc0));
    if(reference) evidence.add(unpack(reference,0xffbc71,true));
  }
  function show(next, reset=true) {
    mode=next;
    stand.visible=floor.visible=mode==='body';
    evidence.visible=mode!=='body';
    if(evidence.children[1])evidence.children[1].visible=mode==='compare';
    floor.position.y=lengths ? -lengths.thigh-lengths.shank-.057*scale : -.86;
    if(reset) {
      halfHeight=mode==='body' ? 1.04*scale : .34*scale;
      controls.target.set(0,mode==='body' ? -.035 : -.22*scale,0);
      orient(mode==='compare' ? 'side' : 'oblique');
      resize();
    }
    render();
  }
  return {set,setTemplate,show,frame,orient,clear(){ stand.visible=evidence.visible=floor.visible=false; render(); }};
};
