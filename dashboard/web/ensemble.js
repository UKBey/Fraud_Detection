const ensembleState = {runs:[],options:{},selected:null,page:1,pages:1,sort:'rank',direction:'asc',request:0,busy:false};
const ensembleMethods = {hard:'Hard voting',soft:'Soft voting',stacking:'Stacking'};

function ensembleResultRow(r,reference=false) {
  const metric=v=>v==null||v===''?'—':pct(Number(v));
  return `<tr${reference?' class="ensemble-reference"':''}><td>${r.rank}</td><td>${reference?'Tek model · Referans':ensembleMethods[r.method]}</td><td>${r.size}</td><td>${esc(r.members)}${reference?'<small class="muted-block">Doğrulamada en iyi tek model</small>':''}</td><td>${metric(r.validation_precision)}</td><td>${metric(r.validation_recall)}</td><td>${metric(r.validation_f1_score)}</td><td>${metric(r.validation_pr_auc_average_precision)}</td><td>${number(r.validation_false_positives)}</td><td>${number(r.validation_false_negatives)}</td><td>${metric(r.test_f1_score)}</td><td>${metric(r.test_pr_auc_average_precision)}</td></tr>`;
}

function ensembleSelection() {
  return [...document.querySelectorAll('[data-ensemble-model]')].filter(input=>input.checked).map(input=>input.value);
}
function ensembleEstimate() {
  const n=ensembleSelection().length,lo=Number($('ensemble-min').value),hi=Math.min(n,Number($('ensemble-max').value));
  let groups=0;
  for(let k=0,c=1;k<=n;k++){if(k>=lo&&k<=hi)groups+=c;c=c*(n-k)/(k+1);}
  const methods=[...document.querySelectorAll('[name="ensemble-method"]')].filter(i=>i.checked).length;
  const datasets=$('ensemble-dataset').value==='all'?state.datasets.length:1;
  $('ensemble-estimate').textContent=`${n} model · veri seçeneği başına ${number(Math.round(groups))} grup · toplam ${number(Math.round(groups)*methods*datasets)} değerlendirme. Stacking her grupta ayrı üst model eğitir.`;
  $('ensemble-start').disabled=ensembleState.busy||n<2||!methods||lo<2||lo>hi;
}
function ensembleAvailability() {
  const choice=$('ensemble-dataset').value;
  for(const model of state.models) {
    const sources=choice==='all'?Object.values(ensembleState.options):[ensembleState.options[choice]||[]];
    const runs=sources.map(rows=>rows.find(r=>r.model===model.id)?.run);
    const ready=runs.filter(r=>r?.status==='completed').length,pending=runs.filter(r=>['queued','running'].includes(r?.status)).length;
    $(`ensemble-model-status-${model.id}`).textContent=`${ready} hazır · ${pending} bekleyen · ${runs.length-ready-pending} eksik`;
  }
  const count=ensembleSelection().length;
  for(const id of ['ensemble-min','ensemble-max']){
    $(id).max=String(Math.max(2,count));
    if(Number($(id).value)>count)$(id).value=String(Math.max(2,count));
  }
  ensembleEstimate();
}
function setupEnsembles() {
  $('ensemble-dataset').innerHTML+=[...state.datasets].map(d=>`<option value="${esc(d.id)}">${esc(d.name)}</option>`).join('');
  $('ensemble-models').innerHTML=state.models.map(m=>`<label><input type="checkbox" data-ensemble-model value="${esc(m.id)}" checked><span>${esc(m.name)}<small id="ensemble-model-status-${esc(m.id)}" class="muted-block">Durum yükleniyor</small></span></label>`).join('');
  $('ensemble-size-filter').innerHTML+=Array.from({length:12},(_,i)=>`<option value="${i+2}">${i+2} model</option>`).join('');
  $('ensemble-form').addEventListener('change',ensembleAvailability);
  $('ensemble-form').addEventListener('submit',async event=>{
    event.preventDefault();if(ensembleState.busy)return;
    ensembleState.busy=true;ensembleEstimate();$('ensemble-message').textContent='Çalışmalar hazırlanıyor...';
    try {
      const payload={dataset:$('ensemble-dataset').value,models:ensembleSelection(),methods:[...document.querySelectorAll('[name="ensemble-method"]')].filter(i=>i.checked).map(i=>i.value),min_size:Number($('ensemble-min').value),max_size:Number($('ensemble-max').value)};
      const result=await api('/api/ensembles',{method:'POST',headers:{'Content-Type':'application/json','X-Dashboard-Token':state.token},body:JSON.stringify(payload)});
      if(result.runs.length)ensembleState.selected=result.runs[0].id;
      $('ensemble-message').textContent=`${result.runs.length} tarama kuyruğa eklendi.${result.errors.length?' Eklenemeyenler: '+result.errors.map(e=>`${e.dataset}: ${e.error}`).join('; '):''}`;
      await loadEnsembles();
    }catch(error){$('ensemble-message').textContent=error.message;}
    finally{ensembleState.busy=false;ensembleEstimate();}
  });
  $('ensemble-run').addEventListener('change',()=>{ensembleState.selected=$('ensemble-run').value;ensembleState.page=1;loadEnsembleResults();});
  for(const id of ['ensemble-method-filter','ensemble-size-filter'])$(id).addEventListener('change',()=>{ensembleState.page=1;loadEnsembleResults();});
  for(const key of ['rank','validation_f1_score','validation_pr_auc_average_precision'])$(`ensemble-sort-${key}`).addEventListener('click',()=>{
    ensembleState.direction=ensembleState.sort===key?(ensembleState.direction==='asc'?'desc':'asc'):(key==='rank'?'asc':'desc');ensembleState.sort=key;ensembleState.page=1;loadEnsembleResults();
  });
  $('ensemble-prev').addEventListener('click',()=>{ensembleState.page=Math.max(1,ensembleState.page-1);loadEnsembleResults();});
  $('ensemble-next').addEventListener('click',()=>{ensembleState.page=Math.min(ensembleState.pages,ensembleState.page+1);loadEnsembleResults();});
  $('ensemble-cancel').addEventListener('click',async()=>{
    try{await api('/api/cancel',{method:'POST',headers:{'Content-Type':'application/json','X-Dashboard-Token':state.token},body:JSON.stringify({id:ensembleState.selected})});await loadEnsembles();}
    catch(error){$('ensemble-progress').textContent=error.message;}
  });
  ensembleEstimate();
}
async function loadEnsembles() {
  try {
    const [jobs,options]=await Promise.all([api('/api/ensembles'),api('/api/ensemble-options')]);
    ensembleState.runs=jobs.runs;ensembleState.options=options.datasets;ensembleAvailability();
    const html=jobs.runs.map(r=>`<option value="${esc(r.id)}">${esc(state.datasets.find(d=>d.id===r.dataset)?.name||r.dataset)} · ${esc(statuses[r.status]||r.status)} · ${date(r.created_at)}</option>`).join('');
    if($('ensemble-run').innerHTML!==html)$('ensemble-run').innerHTML=html;
    if(!jobs.runs.some(r=>r.id===ensembleState.selected))ensembleState.selected=jobs.runs[0]?.id||null;
    $('ensemble-run').value=ensembleState.selected||'';await loadEnsembleResults();
  }catch(error){$('ensemble-progress').textContent=error.message+' Sunucuyu güncel kodla yeniden başlatın.';}
}
async function loadEnsembleResults() {
  const request=++ensembleState.request,id=ensembleState.selected;
  if(!id){$('ensemble-progress').textContent='Henüz birleşim taraması yok.';$('ensemble-results').innerHTML='<tr><td colspan="12">Tarama başlatın veya geçmişten bir çalışma seçin.</td></tr>';$('ensemble-page').textContent='0 sonuç';$('ensemble-cancel').hidden=true;$('ensemble-prev').disabled=$('ensemble-next').disabled=true;return;}
  const query=new URLSearchParams({id,page:ensembleState.page,page_size:25,method:$('ensemble-method-filter').value,size:$('ensemble-size-filter').value,sort:ensembleState.sort,direction:ensembleState.direction});
  try {
  const data=await api('/api/ensemble-results?'+query);if(request!==ensembleState.request)return;
  const phases={validation_cache:'Doğrulama tahminleri',search:'Kombinasyon taraması',final_test:'İlk 10 final testi',completed:'Tamamlandı'};
  $('ensemble-progress').textContent=`${statuses[data.run.status]||data.run.status}${data.progress?` · ${phases[data.progress.phase]||data.progress.phase}: ${number(data.progress.done)} / ${number(data.progress.total)}`:''}${data.run.status==='queued'?' · Bağlı modeller ve boş çalışma sırası bekleniyor.':''}${data.run.error?' · '+data.run.error:''}`;
  $('ensemble-cancel').hidden=!['running','queued'].includes(data.run.status);
  $('ensemble-results').innerHTML=data.items.map(r=>ensembleResultRow(r,Boolean(r.is_reference))).join('')||'<tr><td colspan="12">Bu görünümde henüz birleşim sonucu yok; ilerlemeyi logdan izleyebilirsiniz.</td></tr>';
  ensembleState.page=data.page;ensembleState.pages=data.pages;$('ensemble-page').textContent=`${number(data.candidate_total??data.total)} birleşim${data.baseline?' · 1 referans':''} · Sayfa ${data.page} / ${data.pages}`;
  $('ensemble-prev').disabled=data.page<=1;$('ensemble-next').disabled=data.page>=data.pages;
  $('ensemble-protocol').textContent=JSON.stringify(data.protocol||{},null,2);
  try{const log=await api('/api/log?id='+encodeURIComponent(id));if(request===ensembleState.request)$('ensemble-log').textContent=log.log||'Kuyrukta.';}catch{}
  } catch(error) { if(request===ensembleState.request)$('ensemble-progress').textContent=error.message; }
}
