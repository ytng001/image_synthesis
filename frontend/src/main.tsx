import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './styles.css';
import './extras.css';
import './project.css';
import './generator.css';
import './ux.css';
import './inspector.css';
import './annotation-fix.css';

const API = (import.meta.env.VITE_API_URL ?? 'http://localhost:8000').replace(/\/$/, '');
type Instance = {id:string; class_id:number; points:number[][]};
type ImageItem = {id:string; name:string; url:string; width:number; height:number; instances:Instance[]};
type Asset = {id:string; name:string; url:string; width:number; height:number; class_id?:number; instances?:number; label_url?:string; sampled_transforms?:{foreground_id:string;scale:number;rotation:number;shear:number}[]};
type Project = {id:string; name:string};
type State = {images:ImageItem[]; foregrounds:Asset[]; backgrounds:Asset[]; outputs:Asset[]; projects:Project[]; active_project_id:string};
type Layer = {foreground_id:string; x:number; y:number; scale:number; rotation:number; shear:number; flip_x:boolean; flip_y:boolean; brightness:number; contrast:number; saturation:number; blur:number; noise:number};
type RandomRanges = {scale_min:number; scale_max:number; rotation_min:number; rotation_max:number; shear_min:number; shear_max:number; brightness_min:number; brightness_max:number; contrast_min:number; contrast_max:number; saturation_min:number; saturation_max:number; blur_min:number; blur_max:number; noise_min:number; noise_max:number};
type ResultPolygon = {classId:number; points:number[][]};

const fullUrl = (url: string) => `${API}${url}`;
async function api(path:string, init?:RequestInit) {
  const response = await fetch(`${API}${path}`, init);
  if (!response.ok) throw new Error((await response.text()) || response.statusText);
  return response.json();
}

function UploadBox({label, endpoint, onDone}:{label:string; endpoint:string; onDone:(s:State)=>void}) {
  const ref = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => { ref.current?.setAttribute('webkitdirectory', ''); ref.current?.setAttribute('directory', ''); }, []);
  async function upload(files: FileList | null) {
    if (!files?.length) return;
    setBusy(true);
    try {
      const body = new FormData(); Array.from(files).forEach(file => body.append('files', file, file.name));
      const result = await api(endpoint, {method:'POST', body}); onDone(result.state);
    } catch (error) { alert(`Upload failed: ${String(error)}`); } finally { setBusy(false); }
  }
  return <label className="upload-box"><input ref={ref} type="file" multiple onChange={e => upload(e.target.files)} />
    <span>{busy ? 'Importing…' : label}</span><small>Choose a folder or multiple files</small></label>;
}

function SourceViewer({image, selected, toggle}:{image?:ImageItem; selected:Set<string>; toggle:(id:string)=>void}) {
  if (!image) return <div className="empty">Import a YOLO-seg dataset to inspect its instances.</div>;
  return <div className="source-viewer">
    <div className="image-stage" style={{aspectRatio:`${image.width} / ${image.height}`}}>
      <img src={fullUrl(image.url)} style={{objectFit:'fill'}} />
      <svg viewBox={`0 0 ${image.width} ${image.height}`} preserveAspectRatio="none">
        {image.instances.map((item, i) => <polygon key={item.id} onClick={() => toggle(item.id)}
          points={item.points.map(p => `${p[0]*image.width},${p[1]*image.height}`).join(' ')}
          className={selected.has(item.id) ? 'selected' : ''} style={{'--hue': `${(item.class_id * 47) % 360}`} as React.CSSProperties} />)}
      </svg>
    </div>
    <div className="instance-list">{image.instances.map((item, i) => <button key={item.id} className={selected.has(item.id) ? 'active' : ''} onClick={() => toggle(item.id)}>
      <i style={{background:`hsl(${(item.class_id * 47) % 360} 80% 50%)`}} /> Class {item.class_id} · instance {i + 1}
    </button>)}</div>
  </div>;
}

function App() {
  const [data, setData] = useState<State>({images:[],foregrounds:[],backgrounds:[],outputs:[],projects:[],active_project_id:''});
  const [imageId, setImageId] = useState('');
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [parentId, setParentId] = useState('');
  const [backgroundId, setBackgroundId] = useState('');
  const [layers, setLayers] = useState<Layer[]>([]);
  const [randomize, setRandomize] = useState(true);
  const [allowOverlay, setAllowOverlay] = useState(false);
  const [randomFlipX, setRandomFlipX] = useState(true);
  const [randomFlipY, setRandomFlipY] = useState(false);
  const [ranges, setRanges] = useState<RandomRanges>({scale_min:.8,scale_max:1.2,rotation_min:-12,rotation_max:12,shear_min:-3,shear_max:3,brightness_min:.85,brightness_max:1.15,contrast_min:.9,contrast_max:1.1,saturation_min:.9,saturation_max:1.1,blur_min:0,blur_max:.8,noise_min:0,noise_max:3});
  const [lastOutput, setLastOutput] = useState<Asset | null>(null);
  const [outputCanvas, setOutputCanvas] = useState('640x640');
  const [resizeMode, setResizeMode] = useState<'contain'|'cover'>('cover');
  const [repeatCount, setRepeatCount] = useState(1);
  const [generating, setGenerating] = useState(false);
  const [showResults, setShowResults] = useState(false);
  const [selectedResult, setSelectedResult] = useState<Asset | null>(null);
  const [resultPolygons, setResultPolygons] = useState<ResultPolygon[]>([]);
  const [annotationPreviewUrl, setAnnotationPreviewUrl] = useState('');
  const source = data.images.find(item => item.id === imageId) ?? data.images[0];
  const selectedSourceInstances = source?.instances.filter(instance => selected.has(instance.id)) ?? [];
  const background = data.backgrounds.find(item => item.id === backgroundId) ?? data.backgrounds[0];
  useEffect(() => { api('/api/state').then(setData).catch(() => undefined); }, []);
  useEffect(() => { if (source && !imageId) setImageId(source.id); }, [source, imageId]);
  useEffect(() => { if (background && !backgroundId) setBackgroundId(background.id); }, [background, backgroundId]);
  function toggle(id:string) { setSelected(old => { const next = new Set(old); next.has(id) ? next.delete(id) : next.add(id); if (parentId === id && !next.has(id)) setParentId(next.values().next().value || ''); if (!parentId && next.has(id)) setParentId(id); return next; }); }
  async function addForegrounds() {
    if (!selected.size) return;
    const result = await api('/api/foregrounds', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({instance_ids:[...selected], parent_instance_id:parentId || undefined})});
    setData(result.state); setSelected(new Set()); setParentId('');
  }
  function between(min:number, max:number) { return min + Math.random() * (max - min); }
  function layerBox(layer:Layer) { const fg = data.foregrounds.find(item => item.id === layer.foreground_id); const height = (fg?.height ?? 100) * layer.scale; const width = (fg?.width ?? 100) * layer.scale + Math.abs(Math.tan(layer.shear * Math.PI / 180)) * height; return {x:layer.x, y:layer.y, width, height}; }
  function overlaps(one:Layer, two:Layer) { const a=layerBox(one), b=layerBox(two); return a.x < b.x+b.width && a.x+a.width > b.x && a.y < b.y+b.height && a.y+a.height > b.y; }
  function makeLayer(foreground_id:string, index:number, existing:Layer[]):Layer | null {
    const foreground = data.foregrounds.find(item => item.id === foreground_id);
    for (let attempt=0; attempt<100; attempt++) {
      const scale = randomize ? between(ranges.scale_min, ranges.scale_max) : 1;
      const rotation = randomize ? between(ranges.rotation_min, ranges.rotation_max) : 0;
      const shear = randomize ? between(ranges.shear_min, ranges.shear_max) : 0;
      const brightness = randomize ? between(ranges.brightness_min, ranges.brightness_max) : 1;
      const contrast = randomize ? between(ranges.contrast_min, ranges.contrast_max) : 1;
      const saturation = randomize ? between(ranges.saturation_min, ranges.saturation_max) : 1;
      const blur = randomize ? between(ranges.blur_min, ranges.blur_max) : 0;
      const noise = randomize ? between(ranges.noise_min, ranges.noise_max) : 0;
      const maxX = Math.max(0, (background?.width ?? 400) - (foreground?.width ?? 100) * scale);
      const maxY = Math.max(0, (background?.height ?? 300) - (foreground?.height ?? 100) * scale);
      const candidate = {foreground_id, x:randomize ? between(0, maxX) : 80 + index * 25, y:randomize ? between(0, maxY) : 80 + index * 25, scale, rotation, shear, flip_x:randomize && randomFlipX && Math.random()<.5, flip_y:randomize && randomFlipY && Math.random()<.5, brightness, contrast, saturation, blur, noise};
      if (allowOverlay || !existing.some(item => overlaps(candidate, item))) return candidate;
    }
    return null;
  }
  function addLayer(foreground_id:string) { setLayers(items => { const candidate=makeLayer(foreground_id,items.length,items); if (!candidate) { alert('No free placement was found. Enable overlay, reduce scale, or use a larger background.'); return items; } return [...items,candidate]; }); }
  function rerollLayers() { setLayers(items => { const next:Layer[]=[]; for (const item of items) { const candidate=makeLayer(item.foreground_id,next.length,next); if (!candidate) return items; next.push(candidate); } return next; }); }
  function updateLayer(index:number, change:Partial<Layer>) { setLayers(items => items.map((item, i) => i === index ? {...item, ...change} : item)); }
  async function render() {
    if (!background || !layers.length) return;
    try { const result = await api('/api/compose', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({background_id:background.id, objects:layers, feather:1, allow_overlay:allowOverlay})}); setLastOutput(result); }
    catch (error) { alert(`Synthesis failed: ${String(error)}`); }
  }
  function canvasSettings() { const [width,height]=outputCanvas.split('x').map(Number); return {output_width:width,output_height:height,resize_mode:resizeMode}; }
  async function generateBatch() {
    if (!layers.length || !data.backgrounds.length) return;
    setGenerating(true);
    try {
      for (const bg of data.backgrounds) for (let i=0;i<repeatCount;i++) {
        const objects=layers.map(layer => ({foreground_id:layer.foreground_id,x:0,y:0,random:ranges}));
        await api('/api/compose',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({background_id:bg.id,objects,allow_overlay:allowOverlay,random_position:true,...canvasSettings()})});
      }
      setData(await api('/api/state'));
    } catch(error) { alert(`Generation failed: ${String(error)}`); } finally { setGenerating(false); }
  }
  async function inspectResult(output:Asset) {
    setSelectedResult(output); setResultPolygons([]);
    setAnnotationPreviewUrl(`${API}/api/outputs/${output.id}/visualization?updated=${Date.now()}`);
    if (!output.label_url) return;
    const text=await fetch(fullUrl(output.label_url)).then(response=>response.text());
    setResultPolygons(text.split(/\r?\n/).flatMap(line => { const values=line.trim().split(/\s+/).map(Number); return values.length>=7 && values.length%2 ? [{classId:values[0],points:values.slice(1).reduce<number[][]>((all,value,index)=>index%2===0?[...all,[value,values[index+1]]]:all,[])}] : []; }));
  }
  async function switchProject(id:string) { const next=await api(`/api/projects/${id}/activate`,{method:'POST'}); setData(next); setImageId('');setBackgroundId('');setSelected(new Set());setParentId('');setLayers([]);setLastOutput(null); }
  async function createProject() { const name=window.prompt('New project name'); if (!name?.trim()) return; const next=await api('/api/projects',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name})}); setData(next);setImageId('');setBackgroundId('');setLayers([]); }
  async function renameProject() { const current=data.projects.find(item=>item.id===data.active_project_id); const name=window.prompt('Project name',current?.name); if (!name?.trim()) return; setData(await api(`/api/projects/${data.active_project_id}`,{method:'PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify({name})})); }
  async function deleteProject() { const current=data.projects.find(item=>item.id===data.active_project_id); if (!window.confirm(`Delete project "${current?.name}"? Its local project record will be removed.`)) return; try { const next=await api(`/api/projects/${data.active_project_id}`,{method:'DELETE'}); setData(next);setImageId('');setBackgroundId('');setLayers([]); } catch(error) { alert(String(error)); } }
  async function downloadDataset() {
    try {
      const response = await fetch(`${API}/api/export`);
      if (!response.ok) { alert((await response.text()) || 'Export failed'); return; }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url; a.download = 'dataset_yolo_export.zip'; a.click();
      URL.revokeObjectURL(url);
    } catch (error) { alert(`Export failed: ${String(error)}`); }
  }
  async function clearOutputs() {
  if (!data.outputs.length) return;
  if (!window.confirm(`Delete all ${data.outputs.length} generated images and labels? This cannot be undone.`)) return;
  try {
    const result = await api('/api/outputs', {method:'DELETE'});
    setData(result.state); setLastOutput(null); setSelectedResult(null);
  } catch (error) { alert(`Clear failed: ${String(error)}`); }
}
 return <main>
    <header><div><span className="eyebrow">LOCAL YOLO DATASET SYNTHESIS</span><h1>SynthLab</h1></div><div className="project-bar"><select aria-label="Active project" value={data.active_project_id} onChange={e => switchProject(e.target.value)}>{data.projects.map(project => <option value={project.id} key={project.id}>{project.name}</option>)}</select><button onClick={createProject}>New project</button><button onClick={renameProject} disabled={!data.active_project_id}>Rename</button><button className="danger" onClick={deleteProject} disabled={data.projects.length < 2}>Delete</button></div></header>
    <nav className="app-tabs"><button className={!showResults?'selected':''} onClick={()=>setShowResults(false)}>Create scenes</button><button className={showResults?'selected':''} onClick={()=>setShowResults(true)}>Visualize results <span>{data.outputs.length}</span></button></nav>
    {!showResults && <><section className="intro"><UploadBox label="1. Import labelled source images" endpoint="/api/source-upload" onDone={setData}/><UploadBox label="2. Import background images" endpoint="/api/background-upload" onDone={setData}/>
       <div className="stat"><strong>{data.images.length}</strong> source images</div><div className="stat"><strong>{data.foregrounds.length}</strong> foregrounds</div><div className="stat"><strong>{data.backgrounds.length}</strong> backgrounds</div></section>
    <section className="global-settings"><div><span className="eyebrow">PLACEMENT SETTINGS</span><h2>Random transform parameters</h2><p>Set these before adding a foreground; the values are sampled immediately.</p></div><div className="setting-options"><label><input type="checkbox" checked={randomize} onChange={e => setRandomize(e.target.checked)}/> Randomize when adding</label><label><input type="checkbox" checked={randomFlipX} onChange={e => setRandomFlipX(e.target.checked)}/> Random flip X</label><label><input type="checkbox" checked={randomFlipY} onChange={e => setRandomFlipY(e.target.checked)}/> Random flip Y</label><label><input type="checkbox" checked={allowOverlay} onChange={e => setAllowOverlay(e.target.checked)}/> Allow overlay</label></div>{randomize && <div className="range-grid">{Object.entries(ranges).map(([key, value]) => <label key={key}>{key.replace('_',' ')}<input type="number" step=".1" value={value} onChange={e => setRanges(current => ({...current,[key]:+e.target.value}))}/></label>)}</div>}<button onClick={rerollLayers} disabled={!layers.length}>Re-roll foregrounds</button></section>
    <section className="workspace">
      <aside className="panel sources"><div className="panel-title"><h2>1 · Source instances</h2><button disabled={!selected.size} onClick={addForegrounds}>Add as one composite</button></div>
        <div className="thumb-grid">{data.images.map(item => <button className={`thumb ${item.id === source?.id ? 'chosen' : ''}`} key={item.id} onClick={() => {setImageId(item.id);setSelected(new Set());setParentId('')}}><img src={fullUrl(item.url)}/><span>{item.name}</span><em>{item.instances.length} masks</em></button>)}</div>
        {selectedSourceInstances.length > 1 && <label className="parent-select">Parent object <select value={parentId} onChange={e => setParentId(e.target.value)}>{selectedSourceInstances.map((item, index) => <option key={item.id} value={item.id}>Class {item.class_id} · selected {index + 1}</option>)}</select></label>}
        <SourceViewer image={source} selected={selected} toggle={toggle}/>
      </aside>
      <aside className="panel library"><h2>2 · Foreground library</h2><p className="hint">Each card is an alpha-cut object with its original class preserved.</p>
        <div className="asset-grid">{data.foregrounds.map(fg => <button className="asset" key={fg.id} onClick={() => addLayer(fg.id)}><img src={fullUrl(fg.url)}/><span>{fg.name}</span><b>+ compose</b></button>)}</div>
      </aside>
      <section className="panel compose"><div className="panel-title"><h2>3 · Scene preview</h2><select value={background?.id || ''} onChange={e => setBackgroundId(e.target.value)}>{data.backgrounds.map(bg => <option key={bg.id} value={bg.id}>{bg.name}</option>)}</select></div>
        {background ? <div className="canvas" style={{aspectRatio:`${background.width} / ${background.height}`}}><img src={fullUrl(background.url)}/>{layers.map((layer, index) => { const fg = data.foregrounds.find(x => x.id === layer.foreground_id); return fg && <img key={index} className="placed" src={fullUrl(fg.url)} style={{left:`${layer.x / background.width * 100}%`, top:`${layer.y / background.height * 100}%`, width:`${fg.width * layer.scale / background.width * 100}%`, transform:`rotate(${layer.rotation}deg) scale(${layer.flip_x?-1:1},${layer.flip_y?-1:1}) skewX(${layer.shear}deg)`, filter:`brightness(${layer.brightness}) contrast(${layer.contrast}) saturate(${layer.saturation}) blur(${layer.blur}px)`}}/>; })}</div> : <div className="empty">Import one or more background images.</div>}
        <div className="layers">{layers.map((layer, index) => { const fg = data.foregrounds.find(x => x.id === layer.foreground_id); return <div className="layer" key={index}><b>{fg?.name}</b>
          <label>X<input type="number" value={layer.x} onChange={e => updateLayer(index,{x:+e.target.value})}/></label><label>Y<input type="number" value={layer.y} onChange={e => updateLayer(index,{y:+e.target.value})}/></label>
          <label>Scale<input type="number" min=".05" max="10" step=".1" value={layer.scale} onChange={e => updateLayer(index,{scale:+e.target.value})}/></label><label>°<input type="number" value={layer.rotation} onChange={e => updateLayer(index,{rotation:+e.target.value})}/></label><label>Shear<input type="number" min="-45" max="45" value={layer.shear} onChange={e => updateLayer(index,{shear:+e.target.value})}/></label><button className="remove" onClick={() => setLayers(items => items.filter((_, i) => i !== index))}>×</button></div>; })}</div>
        <div className="generate-row"><label>Output canvas<select value={outputCanvas} onChange={e=>setOutputCanvas(e.target.value)}><option>640x640</option><option>1280x720</option><option>1920x1080</option></select></label><label>Background fit<select value={resizeMode} onChange={e=>setResizeMode(e.target.value as 'contain'|'cover')}><option value="cover">Fill + crop (recommended)</option><option value="contain">Fit + padding</option></select></label><label>Apply X / background<input type="number" min="1" max="100" value={repeatCount} onChange={e=>setRepeatCount(Math.max(1,+e.target.value))}/></label><button className="render" disabled={!layers.length || !data.backgrounds.length || generating} onClick={generateBatch}>{generating?'Generating…':'Generate'}</button></div>
        <button className="preview-render" disabled={!background || !layers.length} onClick={render}>Preview one image + YOLO labels</button>
        {lastOutput && <div className="output"><img src={fullUrl(lastOutput.url)}/><div><b>Rendered {lastOutput.instances} visible instance(s).</b><a href={fullUrl(lastOutput.url)} target="_blank">Open image</a>{lastOutput.label_url && <a href={fullUrl(lastOutput.label_url)} target="_blank">Open YOLO labels</a>}</div></div>}
      </section>
    </section></>}
    {showResults && <section className="results"><div className="result-heading-actions"><button className="pill-action" disabled={!data.outputs.length} onClick={downloadDataset}>Download all (images + labels)</button><button className="pill-action pill-danger" disabled={!data.outputs.length} onClick={clearOutputs}>Clear all</button><strong>{data.outputs.length} images</strong></div><UploadBox label="Import generated image + YOLO labels" endpoint="/api/result-upload" onDone={setData}/><div className="result-grid">{data.outputs.slice().reverse().map(output=><article key={output.id}><button className="result-image" onClick={()=>inspectResult(output)}><img src={fullUrl(output.url)}/><span>Inspect annotations</span></button><b>{output.instances ?? 0} visible instances</b><a href={fullUrl(output.url)} download>Download image</a>{output.label_url && <a href={fullUrl(output.label_url)} download>Download YOLO labels</a>}</article>)}</div>{!data.outputs.length && <div className="empty">Nothing generated yet. Build a scene, choose an output canvas, then generate a batch.</div>}</section>}
    {selectedResult && <div className="annotation-modal" role="dialog" aria-modal="true" onClick={()=>setSelectedResult(null)}><div className="annotation-dialog" onClick={event=>event.stopPropagation()}><div className="panel-title"><div><span className="eyebrow">ANNOTATION INSPECTOR</span><h2>{selectedResult.instances ?? 0} labelled instances</h2></div><button onClick={()=>setSelectedResult(null)}>Close</button></div><div className="annotation-stage"><div className="annotation-canvas"><img src={annotationPreviewUrl}/></div></div><p className="hint">This preview is rendered directly from the exported YOLO file, so its classes and segment boundaries match the downloadable labels.</p></div></div>}
  </main>;
}
createRoot(document.getElementById('root')!).render(<App/>);
