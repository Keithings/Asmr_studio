"use strict";
function initVoiceTools(host) {
const $ = id => document.getElementById("vt-"+id);
const base = "/api/v1/lf";
const ears = {mix:"原声",left:"左耳",right:"右耳"};
const labels = {split:"拆分声道",transcribe:"Whisper 转录",translate:"Qwen 翻译",enhance:"Qwen 增强",drama:"Drama 3",auk:"AuK"};
const states = {queued:"排队中",running:"处理中",done:"已完成",failed:"失败"};
const player = $("player");
host.registerAudio(player);
let targetLine = null;
let assets = [], segments = [], cueSource = "", ear = "mix";
let context, sourceNode, splitter, mono, pollToken = 0;
const activeActions = new Set();
let transcripts = {}, transcriptLoad, pendingWrite = Promise.resolve();
function loadTranscripts() {
  if (!transcriptLoad) transcriptLoad = api("/reference-texts").then(data => { transcripts = data; })
    .catch(err => { transcriptLoad = null; throw err; });
  return transcriptLoad;
}
function scope() {
  return {channel:$("refChannel").value, start:Number($("refStart").value || 0),
    end:$("refEnd").value === "" ? null : Number($("refEnd").value)};
}
function sameScope(a, b) {
  return a.channel === b.channel && a.start === b.start && a.end === b.end;
}
function transcript(asset, range) {
  return transcripts[asset]?.find(row => sameScope(row, range))?.text || "";
}
function fillTranscript() {
  $("refText").value = transcript($("reference").value, scope());
}
async function saveTranscript(asset, range, text) {
  await loadTranscripts();
  text = text.trim();
  if (!asset) throw Error("请先选择参考音色");
  if (range.start < 0 || (range.end !== null && range.end <= range.start)) throw Error("请检查参考片段的起止时间");
  const write = pendingWrite.then(async () => {
    if (transcript(asset, range) === text) return;
    await api("/reference-texts", {method:"PUT", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({asset, ...range, text})});
    const rows = (transcripts[asset] || []).filter(row => !sameScope(row, range));
    if (text) rows.push({...range, text});
    transcripts[asset] = rows;
  });
  pendingWrite = write.catch(() => {});
  return write;
}
function saveCurrentTranscript() {
  const text = $("refText").value.trim();
  return text ? saveTranscript($("reference").value, scope(), text) : Promise.resolve();
}
function status(text, error=false) { $("status").textContent=text; $("status").classList.toggle("error", error); }
async function api(path, options) {
  const r = await fetch(base+path,options);
  if(!r.ok) { let detail; try { detail=(await r.json()).detail; } catch {} throw Error(typeof detail==="string"?detail:JSON.stringify(detail)||r.statusText); }
  return r.json();
}
function handle(fn) { return async (...args) => {try { await fn(...args); } catch(e) {status(e.message,true);host.toast(e.message,true);} }; }
function btn(text, fn) { const el=document.createElement("button"); el.textContent=text; el.onclick=handle(fn); return el; }
function url(id){return base+"/media/"+encodeURIComponent(id)+"/audio";}
function escTime(v) { return Number(v).toFixed(2); }
function getRange() {
  const start=Number($("start").value||0), end=$("end").value===""?null:Number($("end").value);
  if(!Number.isFinite(start)||start<0||(end!==null&&(!Number.isFinite(end)||end<=start)))throw Error("请检查选段的起止时间");
  return {start,end};
}
async function refreshAssets() {
  const [media] = await Promise.all([api("/media"), loadTranscripts()]);
  assets=media.items;
  for(const id of ["source","reference","editSource"]){
    const sel=$(id), prev=sel.value;
    sel.replaceChildren(new Option("选择素材",""),...assets.map(a=>new Option(a.name+" · "+escTime(a.dur)+" 秒",a.id)));
    if(id==="reference"){
      const group=document.createElement("optgroup");group.label="音色素材库";
      for(const ref of host.refs())group.append(new Option(ref.name,"ref:"+ref.id));
      sel.append(group);
    }
    sel.value=prev;
  }
}
function routeAudio() {
  if(!sourceNode)return;
  sourceNode.disconnect();splitter.disconnect();mono.disconnect();
  if(ear==="mix")sourceNode.connect(context.destination);
  else {
    sourceNode.connect(splitter);splitter.connect(mono,ear==="left"?0:1);
    mono.connect(context.destination);
  }
}
async function monitor(which) {
  if(which!=="mix" && (!assets.find(a=>a.id===$("source").value)||player.readyState===0))throw Error("请先选择并载入音频");
  if(!context){
    context=new AudioContext();sourceNode=context.createMediaElementSource(player);
    splitter=context.createChannelSplitter(2);mono=context.createGain();
  }
  await context.resume();ear=which;routeAudio();
  document.querySelectorAll("[data-ear]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.ear===ear)));
}
function setSource(id) {
  const a=assets.find(item=>item.id===id);
  $("source").value=id;player.pause();ear="mix";routeAudio();
  document.querySelectorAll("[data-ear]").forEach(b=>{
    b.disabled=!a || (b.dataset.ear!=="mix"&&a.ch<2);
    b.setAttribute("aria-pressed",String(b.dataset.ear==="mix"));
  });
  if(a)player.src=url(id);else player.removeAttribute("src");
  $("start").value=0;$("end").value="";$("loop").checked=false;
  $("split").disabled=!a||a.ch<2;
  $("channel").value=a&&a.ch>=2?"both":"mix";
  for(const opt of $("channel").options)opt.disabled=(!a||a.ch<2)&&["both","right"].includes(opt.value);
  if(!$("reference").value){$("reference").value=id;resetReference();}
  $("editSource").value=id;
  if(cueSource!==id){segments=[];drawCues();}
}
function resetReference(){
  const id=$("reference").value;
  const asset=id.startsWith("ref:") ? host.refs().find(ref=>ref.id===id.slice(4)) : assets.find(item=>item.id===id);
  const last=transcripts[id]?.at(-1);
  $("refStart").value=last?.start ?? 0;$("refEnd").value=last?.end ?? "";
  $("refChannel").value=last?.channel || "mix";
  fillTranscript();
  $("refChannel").disabled=!asset||asset.ch<2;
}
$("reference").onchange=resetReference;
for(const field of ["refChannel","refStart","refEnd"])$(field).onchange=fillTranscript;
let transcriptTimer;
function commitText() {
  clearTimeout(transcriptTimer);
  remember();
  return saveCurrentTranscript();
}
$("refText").oninput=event=>{
  clearTimeout(transcriptTimer);
  if(!event.isComposing)transcriptTimer=setTimeout(handle(commitText),450);
};
$("refText").onchange=handle(commitText);
$("saveRefText").onclick=handle(async()=>{
  if(!$("refText").value.trim())throw Error("请先填写参考录音里的原话");
  await commitText();host.toast("已保存原话，下次选这段录音会自动带出");
});
$("source").onchange=()=>setSource($("source").value);
document.querySelectorAll("[data-ear]").forEach(b=>b.onclick=handle(()=>monitor(b.dataset.ear)));
player.addEventListener("play",handle(async()=>{if(context)await context.resume();
 if($("loop").checked){const r=getRange();if(player.currentTime<r.start || (r.end&&player.currentTime>=r.end))player.currentTime=r.start;}
}));
player.ontimeupdate=()=>{if(!$("loop").checked||player.paused)return;const end=Number($("end").value)||player.duration;
 if(end>Number($("start").value)&&player.currentTime>=end)player.currentTime=Number($("start").value)||0;};
player.onended=handle(async()=>{if($("loop").checked){player.currentTime=getRange().start;await player.play();}});
$("refresh").onclick=handle(refreshAssets);
async function uploadFile(input,asReference) {
  const f=input.files[0];if(!f)return;
  try {
    status("正在导入 "+f.name);const body=new FormData();body.append("file",f);
    const response=await api(asReference?"/refs":"/media/upload",{method:"POST",body});
    const item=asReference?response.ref:response.item;
    if(asReference)await host.refreshRefs();
    await refreshAssets();
    if(asReference){$("reference").value="ref:"+item.id;resetReference();remember();host.toast("原文件已存入音色库，并设为本轮参考");}
    else setSource(item.id);
    status("已导入 "+item.name);
  } finally {input.value="";}
}
$("upload").onchange=handle(()=>uploadFile($("upload"),false));
$("refUpload").onchange=handle(()=>uploadFile($("refUpload"),true));
function drawCues() {
  const list=$("segments");list.replaceChildren();$("srt").disabled=!segments.length;$("translateRows").disabled=!segments.length;
  const lrc=$("lrc");
  lrc.replaceChildren();
  for(const channel of new Set(segments.map(row=>row.channel))){
    const suffix=channel==="mix"?"":ears[channel];
    lrc.append(btn("导出"+suffix+" LRC",()=>exportLrc(channel,suffix)));
  }
  for(const [i,row] of segments.entries()){
    const div=document.createElement("div");div.className="cue";const controls=document.createElement("div"),texts=document.createElement("div");
    controls.append(btn((ears[row.channel]||"原声")+" "+escTime(row.start)+"s",async()=>{
      if(cueSource!==$("source").value||!player.src)throw Error("请先选择这组字幕的原始素材");
      $("start").value=row.start;$("end").value=row.end;$("loop").checked=true;
      await monitor(row.channel);player.currentTime=row.start;await player.play();
    }));
    const use=btn("采用这句",async()=>{ $("sourceText").value=row.text;
      $("targetText").value=row.translation||row.text;$("translation").value=row.translation||"";
      if(cueSource===$("source").value){$("start").value=row.start;$("end").value=row.end;
        if($("reference").value===cueSource){
          $("refStart").value=row.start;$("refEnd").value=row.end;
          $("refChannel").value=$("refChannel").disabled?"mix":row.channel;
          $("refText").value=row.text;remember();await saveCurrentTranscript();
        }}
      status("已采用第 "+(i+1)+" 句，可调整台词和参考音色。");});
    use.className="use";controls.append(use);
    if(cueSource)controls.append(btn("用作参考音色",()=>{
      $("reference").value=cueSource;resetReference();
      $("refStart").value=row.start;$("refEnd").value=row.end;
      $("refChannel").value=$("refChannel").disabled?"mix":row.channel;
      $("refText").value=row.text;setEngine("drama");remember();
      host.toast("已设为 Drama 3 本轮参考音色");return saveCurrentTranscript();
    }));
    for(const field of row.translation===undefined?["text"]:["text","translation"]){
      const ta=document.createElement("textarea");ta.rows=1;ta.value=row[field];
      ta.setAttribute("aria-label",(field==="text"?"原文":"译文")+" 第"+(i+1)+"句");
      ta.oninput=()=>{row[field]=ta.value;};texts.append(ta);
    }
    div.append(controls,texts);list.append(div);
  }
}
$("useTranslation").onclick=handle(()=>{if(!$("translation").value.trim())throw Error("请先生成或填写译稿");$("targetText").value=$("translation").value;});
function exportLrc(channel,suffix){
  function stamp(t){
    const ms=Math.round(t*1000);
    const min=String(Math.floor(ms/60000)).padStart(2,"0");
    const sec=String(Math.floor(ms/1000)%60).padStart(2,"0");
    const fraction=String(ms%1000).padStart(3,"0").replace(/0$/,"");
    return "["+min+":"+sec+"."+fraction+"]";
  }
  const rows=segments.filter(r=>r.channel===channel);
  const text=rows.map(r=>stamp(r.start)+" "+(r.translation||r.text).replace(/[\r\n]+/g," ")+"\n"+stamp(r.end)).join("\n")+"\n";
  downloadSubtitles(text,"台本字幕"+suffix+".lrc");
}
function downloadSubtitles(text,filename){
  const a=document.createElement("a");a.href=URL.createObjectURL(new Blob(["\uFEFF"+text],{type:"text/plain;charset=utf-8"}));
  a.download=filename;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
}
$("srt").onclick=()=>{
  function stamp(t){return new Date(Math.round(t*1000)).toISOString().slice(11,23).replace(".",",");}
  const text=segments.map((r,i)=>[i+1,stamp(r.start)+" --> "+stamp(r.end),(r.channel==="mix"?"":"["+ears[r.channel]+"] ")+(r.translation||r.text)].join("\n")).join("\n\n")+"\n";
  downloadSubtitles(text,"台本字幕.srt");
};
async function refreshJobs(selected){
  const jobs=await api("/voice/jobs"),sel=$("history"),old=selected||sel.value;
  sel.replaceChildren(new Option("选择记录",""),...jobs.map(j=>new Option(new Date(j.created*1000).toLocaleTimeString()+" · "+labels[j.action]+" · "+states[j.status]+" · "+j.name,j.id)));
  sel.value=old;
}
function setRows(rows,media){
  if(media && media!==$("source").value && assets.some(x=>x.id===media))setSource(media);
  segments=rows.map(r=>({...r}));cueSource=media;drawCues();
}
async function result(job) {
  $("outputs").replaceChildren();const res=job.result||{};
  if(res.segments){setRows(res.segments,job.media);if(!res.segments.length)status("转录完成，所选范围没有检测到台词");}
  if(res.text){
    if(job.action==="translate")$("translation").value=res.text;
    else {
      const draft=document.createElement("textarea");draft.rows=3;draft.value=res.text;draft.setAttribute("aria-label","增强结果");
      $("outputs").append(draft);
      const target=job.target||res.target;
      for(const tool of target?[target]:["drama","auk"]){
        $("outputs").append(btn(tool==="drama"?"用于 Drama 3 台词":"用于 AuK 编辑指令",()=>{
          $(tool==="drama"?"targetText":"editPrompt").value=draft.value;
        }));
      }
    }
  }
  if(res.materials?.length){
    await refreshAssets();await host.updateMaterials();
    for(const item of res.materials){
      const section=document.createElement("div");section.className="result";
      const name=document.createElement("strong");name.textContent=item.name;
      const audio=document.createElement("audio");audio.controls=true;audio.preload="none";
      audio.src=base+"/voice/jobs/"+job.id+"/files/"+item.file;
      const down=document.createElement("a");down.href=audio.src;down.download=item.file;down.textContent="下载 WAV";
      const bench=document.createElement("a");bench.href="/sfxbench?mid="+encodeURIComponent(item.id);bench.textContent="在处理台打开";bench.target="_blank";bench.rel="noopener";
      section.append(name,audio,btn("用 AuK 编辑",()=>{if(!assets.some(x=>x.id===item.id))throw Error("该素材已从导入台移除");
        setSource(item.id);$("editPrompt").focus();}),down,bench);
      const frame=window.frameElement;
      if(job.action==="auk" && frame?.applyTimelineEdit && job.media===new URLSearchParams(location.search).get("mid")){
        const apply=btn(frame.dataset.applyLabel,async()=>{
          apply.disabled=true;
          try {await frame.applyTimelineEdit(job.media,item.id);}
          finally {apply.disabled=false;}
        });
        section.append(apply);
      } else if(job.action==="auk" && job.line_origin && !frame?.applyTimelineEdit){
        section.append(btn("将编辑结果用于原台词",async()=>{
          await host.save();
          const applied=await api("/voice/jobs/"+job.id+"/apply",{method:"POST"});
          host.applied(applied.sid,applied.uid,applied.dur);status("已写入原台词，原声保存在导入台");host.toast("已更新台词音频");
        }));
      }
      $("outputs").append(section);
    }
  }
}
async function follow(id){
  const token=++pollToken;
  for(;;){
    const job=await api("/voice/jobs/"+id);
    if(token!==pollToken)return;
    status(labels[job.action]+" · "+states[job.status]+(job.error?"\n"+job.error:""),job.status==="failed");
    if(job.status==="done"||job.status==="failed"){await refreshJobs(id);if(job.status==="done")await result(job);return;}
    await new Promise(r=>setTimeout(r,1300));
  }
}
async function submit(action, fields) {
  if(activeActions.has(action))return;activeActions.add(action);
  try{
    const data={action,...fields};
    if(data.media && data.media===$("source").value && ["split","transcribe","drama","auk"].includes(action))Object.assign(data,getRange());
    const j=await api("/voice/jobs",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)});
    $("outputs").replaceChildren();await refreshJobs(j.id);await follow(j.id);
  } finally {activeActions.delete(action);}
}
$("history").onchange=handle(async()=>{if($("history").value)await follow($("history").value);});
$("jobsRefresh").onclick=handle(()=>refreshJobs());
$("split").onclick=handle(()=>submit("split",{media:$("source").value}));
$("asr").onclick=handle(()=>submit("transcribe",{media:$("source").value,language:$("language").value,channel:$("channel").value}));
$("translate").onclick=handle(()=>submit("translate",{text:$("sourceText").value}));
$("translateRows").onclick=handle(()=>submit("translate",{media:cueSource,segments:segments.map(({text,start,end,channel})=>({text,start,end,channel}))}));
$("enhanceDrama").onclick=handle(()=>submit("enhance",{target:"drama",text:$("targetText").value,instruction:$("direction").value}));
$("enhanceAuk").onclick=handle(()=>submit("enhance",{target:"auk",instruction:$("editPrompt").value}));

$("editAudio").onclick=handle(()=>submit("auk",{media:$("editSource").value,instruction:$("editPrompt").value,seed:Number($("seed").value),seconds:$("seconds").value?Number($("seconds").value):null}));
function useText(replace){
  const text=$("targetText").value.trim();
  if(!text)throw Error("请先填写或采用译稿");
  host.insert(text,replace?targetLine:null);
  if(replace)targetLine.original=text;
  host.toast(replace?"已更新台词":"已追加到台本");
}
$("appendText").onclick=handle(()=>useText(false));
$("replaceText").onclick=handle(()=>useText(true));
function setEngine(value, persist=true) {
  $("engine").value=value;$("settings").hidden=value!=="drama";
  host.engineChanged();
  if(persist)remember();
  if(value==="drama")handle(refreshAssets)();
}
const fields=["engine","reference","refChannel","refStart","refEnd","refText","seed"];
function remember(){
  rememberLast();
  const sid=host.script()?.id;
  if(!sid)return;
  host.saveVoiceSettings({engine:$("engine").value,reference:referenceSettings()});
}
function rememberLast(){
  const asset=$("reference").value;
  if (asset && $("engine").value==="drama" && $("refText").value.trim())
    localStorage.setItem("lf.lastDramaReference", JSON.stringify({asset,...scope()}));
}
async function restore(sid){
  await refreshAssets();
  if(host.script()?.id!==sid)return;
  let prefs={};
  const saved=host.script().voice_settings;
  if(saved){
    const ref=saved.reference||{};
    prefs={engine:saved.engine, reference:ref.library?"ref:"+ref.library:ref.media,
      refChannel:ref.channel,refStart:ref.start,refEnd:ref.end||"",refText:ref.reference_text,seed:ref.seed};
  }else{
    try{prefs=JSON.parse(localStorage.getItem("lf.voice."+sid))||{};}catch{}
  }
  if(!saved && !prefs.reference){
    try {
      const last=JSON.parse(localStorage.getItem("lf.lastDramaReference"));
      if(last && transcript(last.asset,last))Object.assign(prefs,{reference:last.asset,
        refChannel:last.channel,refStart:last.start,refEnd:last.end??""});
    }catch{}
  }
  $("reference").value=prefs.reference||"";
  resetReference();
  const validRef=Boolean($("reference").value);
  if(validRef){
    for(const key of ["refChannel","refStart","refEnd"])if(prefs[key]!==undefined)$(key).value=prefs[key];
    fillTranscript();
    if(!$("refText").value && prefs.refText)$("refText").value=prefs.refText;
  }
  $("seed").value=prefs.seed??2032;
  setEngine(prefs.engine==="index"?"index":"drama",false);
  if(!saved && (prefs.engine || validRef))remember();
  else if(validRef)rememberLast();
}
$("engine").onchange=()=>{setEngine($("engine").value);host.showRender();};
for(const key of fields.filter(key=>key!=="engine"))$(key).addEventListener("change",remember);
function referenceSettings(){
  const id=$("reference").value;
  const reference={reference_text:$("refText").value.trim(),channel:$("refChannel").value,
    start:Number($("refStart").value||0),end:$("refEnd").value||null,seed:Number($("seed").value)};
  if(id.startsWith("ref:"))reference.library=id.slice(4);
  else reference.media=id;
  return reference;
}
async function renderSettings(){
  if($("engine").value!=="drama")return {engine:"index"};
  await api("/voice/engines");
  const id=$("reference").value, reference_text=$("refText").value.trim();
  if(!id || !reference_text)throw Error("请在生成面板选择 Drama 3 的参考音色，并填写这段录音的原话");
  remember();
  await saveCurrentTranscript();
  return {engine:"drama",reference:referenceSettings()};
}
async function activate(mid){
  await refreshAssets();
  if(mid || !$("source").value)setSource(mid&&assets.some(x=>x.id===mid)?mid:"");
  await refreshJobs();
}
$("tools").ontoggle=handle(async()=>{
  if($("tools").open && !$("tools").dataset.opening)await activate(host.selectedMedia());
  if(!$("tools").open)player.pause();
});
async function open(mid, timelineRange){
  targetLine=null;$("replaceText").hidden=true;
  host.openDesk();$("tools").dataset.opening="1";$("tools").open=true;
  try {
    await activate(mid);
    if(timelineRange){
      $("start").value=timelineRange.start;
      $("end").value=timelineRange.end;
      $("editPrompt").focus({preventScroll:true});
      $("aukPane").scrollIntoView({block:"start"});
    }else $("tools").scrollIntoView({block:"start"});
  }
  finally {delete $("tools").dataset.opening;}
}
async function openLine(line,editAudio){
  const target={sid:host.script().id,uid:line.uid,original:line.text};
  let mid;
  if(editAudio){
    await host.save();
    mid=(await api("/voice/scripts/"+target.sid+"/lines/"+line.uid+"/edit-source",{method:"POST"})).id;
  }
  await open(mid);
  targetLine=target;$("replaceText").hidden=false;
  $("sourceText").value=line.text;$("targetText").value=line.text;$("translation").value="";
  $(editAudio?"editPrompt":"direction").focus();
}
const legacyText=new URLSearchParams(location.hash.slice(1)).get("text");
if(legacyText)$("targetText").value=legacyText;
async function editTranscript(ref){
  await loadTranscripts();
  await pendingWrite;
  const asset="ref:"+ref.id, whole={channel:"mix",start:0,end:null};
  const ranges=[whole,...(transcripts[asset]||[]).filter(r=>!sameScope(r,whole))];
  const wrap=document.createElement("div"), select=document.createElement("select");
  for(const [i,r] of ranges.entries())select.add(new Option(i===0?"整段录音 · 原声":
    ears[r.channel]+" · "+r.start+" 秒至"+(r.end===null?"结尾":r.end+" 秒"),String(i)));
  const ta=document.createElement("textarea");ta.rows=4;ta.style.width="100%";
  ta.placeholder="填入这段参考录音里实际说的话";ta.setAttribute("aria-label","参考录音原文");
  select.onchange=()=>{ta.value=transcript(asset,ranges[select.selectedIndex]);};
  select.onchange();wrap.append(select,ta);
  host.modal(ref.name+" · 参考录音原文",wrap,async()=>{
    const range=ranges[select.selectedIndex];
    try{
      await saveTranscript(asset,range,ta.value);
      if($("reference").value===asset && sameScope(scope(),range)){fillTranscript();remember();}
      host.toast("参考录音原文已保存");
    }catch(e){host.toast(e.message,true);return false;}
  },"保存原文");
}
return {open:handle(open),openLine:handle(openLine),editTranscript:handle(editTranscript),setEngine,restore:handle(restore),renderSettings,refresh:handle(refreshAssets)};
}
