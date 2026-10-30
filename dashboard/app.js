const state = { token: '', models: [], datasets: [], runs: [], selected: null, detailId: null, analysis: null, splits: [], timeline: [], starting: false };
const $ = id => document.getElementById(id);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const number = value => value != null && Number.isFinite(Number(value)) ? new Intl.NumberFormat('tr-TR').format(Number(value)) : '—';
const pct = value => Number.isFinite(Number(value)) && value != null ? `${(Number(value) * 100).toFixed(1)}%` : '—';
const date = value => value ? new Intl.DateTimeFormat('tr-TR', {dateStyle:'medium', timeStyle:'short'}).format(new Date(value)) : '—';
const statuses = {completed:'Tamamlandı',running:'Çalışıyor',queued:'Sırada',failed:'Başarısız',interrupted:'Kesildi',cancelled:'Durduruldu'};
const names = Object.fromEntries([['full','Full baseline'],['no_balance','No-balance'],['behavioral','Behavioral'],['graph','Behavioral + Graph'],['graphsage','GraphSAGE']]);

async function api(path, options) {
  const response = await fetch(path, options);
  let data;
  try { data = await response.json(); } catch { throw new Error('API yanıtı okunamadı. Dashboard sunucusunu başlatın.'); }
  if (!response.ok) throw new Error(data.error || `Sunucu hatası: ${response.status}`);
  return data;
}

function screen() {
  const id = location.hash.slice(1) || 'overview';
  const target = document.getElementById(id) || $('overview');
  document.querySelectorAll('.screen').forEach(item => item.classList.toggle('active', item === target));
  document.querySelectorAll('.nav-link').forEach(item => item.classList.toggle('active', item.dataset.screen === target.id));
  $('screen-title').textContent = ({overview:'Genel bakış',models:'Sonuç geçmişi',train:'Eğitim merkezi',data:'Veri ve sinyaller'})[target.id];
  if (target.id === 'data' && !dataLoaded) { dataLoaded = true; loadData(); }
}

function completedLatest(dataset) {
  const latest = new Map();
  state.runs.filter(r => r.status === 'completed' && r.metrics && r.dataset === dataset).sort((a,b) => (Date.parse(b.finished_at) || 0) - (Date.parse(a.finished_at) || 0)).forEach(r => { if (!latest.has(r.model)) latest.set(r.model, r); });
  return [...latest.values()].sort((a,b) => b.metrics.f1_score - a.metrics.f1_score);
}

function renderOverview() {
  const latest = completedLatest($('overview-dataset').value);
  const best = latest[0];
  $('best-model').textContent = best ? best.model_name : 'Sonuç bulunamadı';
  $('best-f1').textContent = best ? pct(best.metrics.f1_score) : '—';
  const metrics = best?.metrics || {};
  $('overview-metrics').innerHTML = [
    ['Test işlemi', number(metrics.test_rows), $('overview-dataset').value.startsWith('elliptic') ? 'Yalnızca etiketli işlemler' : 'Temporal holdout'],
    [$('overview-dataset').value.startsWith('elliptic') ? 'Yasa dışı işlem' : 'Fraud vakası', number(metrics.test_fraud_rows), metrics.test_rows ? `${pct(metrics.test_fraud_rows / metrics.test_rows)} etiketli örnek oranı` : '—'],
    ['PR-AUC', best ? pct(metrics.pr_auc_average_precision) : '—', best?.model_name || '—'],
    ['Kaydedilmiş çalışma', number(state.runs.filter(r => r.dataset === $('overview-dataset').value).length), `${state.runs.filter(r => r.dataset === $('overview-dataset').value && !r.legacy && r.status === 'completed').length} yeni eğitim`]
  ].map(([label,value,detail]) => `<article class="metric"><span>${esc(label)}</span><strong>${esc(value)}</strong><small>${esc(detail)}</small></article>`).join('');
  $('quality-chart').innerHTML = latest.length ? latest.map(run => `<div class="chart-group" data-name="${esc(run.model_name)}">${['precision','recall','f1_score'].map(key => `<i class="bar ${key === 'f1_score' ? 'f1' : key}" style="height:${Math.max(0,Math.min(100,Number(run.metrics[key])*100))}%" title="${esc(run.model_name)} · ${key}: ${pct(run.metrics[key])}"></i>`).join('')}</div>`).join('') : '<p class="empty">Henüz test sonucu yok.</p>';
  const max = Math.max(1,...latest.map(run => run.metrics.false_negatives || 0));
  $('missed-cases').innerHTML = latest.map(run => `<div class="rank-item"><span>${esc(run.model_name)}</span><b>${number(run.metrics.false_negatives)} FN</b><i><em style="width:${(run.metrics.false_negatives || 0)/max*100}%"></em></i></div>`).join('');
}

function renderModels() {
  $('model-table').innerHTML = completedLatest($('scorecard-dataset').value).map((run,index) => `<tr class="${index === 0 ? 'best' : ''}"><td>${esc(run.model_name)}</td><td>${date(run.finished_at)}${run.legacy ? '<small class="muted-block">Dosya tarihi</small>' : ''}</td><td>${pct(run.metrics.precision)}</td><td>${pct(run.metrics.recall)}</td><td>${pct(run.metrics.f1_score)}</td><td>${pct(run.metrics.pr_auc_average_precision)}</td><td>${number(run.metrics.false_positives)}</td><td>${number(run.metrics.false_negatives)}</td></tr>`).join('') || '<tr><td colspan="8">Bu veri kümesi için tamamlanmış sonuç yok.</td></tr>';
  const model = $('history-model').value, status = $('history-status').value;
  const filtered = state.runs.filter(run => (model === 'all' || run.model === model) && (status === 'all' || run.status === status));
  $('history-table').innerHTML = filtered.length ? filtered.map(run => `<tr><td>${esc(run.model_name)}<small class="muted-block">${esc(run.dataset)} · ${run.legacy ? 'Mevcut dosya' : esc(run.id)}</small></td><td>${date(run.finished_at || run.started_at || run.created_at)}${run.legacy ? '<small class="muted-block">Dosya tarihi</small>' : ''}</td><td><span class="status-pill ${esc(run.status)}">${esc(statuses[run.status] || run.status)}</span></td><td>${pct(run.metrics?.f1_score)}</td><td>${pct(run.metrics?.pr_auc_average_precision)}</td><td><button class="link-button" data-run="${esc(run.id)}">Detay</button></td></tr>`).join('') : '<tr><td colspan="6">Bu filtreyle sonuç bulunamadı.</td></tr>';
  document.querySelectorAll('[data-run]').forEach(button => button.addEventListener('click', () => { showDetail(button.dataset.run); }));
  syncThresholdLab();
  updateCompare();
}

let labRunId = '', labRequest = 0, labTimer;
function syncThresholdLab() {
  const select = $('live-threshold-run'), dataset = $('scorecard-dataset').value;
  const runs = state.runs.filter(run => run.dataset === dataset && run.status === 'completed' && run.metrics && !run.legacy);
  const previous = select.value;
  const options = runs.map(run => `<option value="${esc(run.id)}">${esc(run.model_name)} · ${date(run.finished_at)}</option>`).join('');
  if (select.innerHTML !== options) select.innerHTML = options;
  const selected = runs.find(run => run.id === previous) || runs.find(run => run.model === 'risk_rules') || runs[0];
  select.value = selected?.id || '';
  $('live-threshold').disabled = !selected;
  if (!selected) {
    labRequest++; labRunId = ''; $('live-threshold-value').value = '—';
    $('live-threshold-result').innerHTML = '<p class="field-note">Bu veri kümesinde kayıtlı tahmini olan yeni çalışma bulunamadı.</p>';
  } else if (labRunId !== selected.id) {
    labRunId = selected.id;
    $('live-threshold').value = selected.metrics.decision_threshold ?? selected.metrics.frozen_validation_threshold ?? 0.5;
    updateThresholdLab();
  }
}

async function updateThresholdLab() {
  const id = $('live-threshold-run').value, threshold = Number($('live-threshold').value), request = ++labRequest;
  if (!id) return;
  $('live-threshold-value').value = threshold.toFixed(6);
  $('live-threshold-result').innerHTML = '<p class="field-note">Hesaplanıyor...</p>';
  try {
    const data = await api(`/api/analysis?${new URLSearchParams({id, threshold})}`);
    if (request !== labRequest) return;
    const run = state.runs.find(item => item.id === id);
    $('live-threshold-result').innerHTML = `<div class="analysis-summary">${[['Precision',pct(data.precision)],['Recall',pct(data.recall)],['F1',pct(data.f1)],['Yanlış alarm',number(data.fp)],['Kaçırılan',number(data.fn)],['PR-AUC · sabit',pct(run?.metrics?.pr_auc_average_precision)]].map(([label,value]) => `<span>${label}<b>${value}</b></span>`).join('')}</div>${['risk_rules','fixed_rules'].includes(run?.model) ? '<p class="field-note">Algoritmanın skoru göreli risktir; kalibre edilmiş fraud olasılığı değildir.</p>' : ''}`;
  } catch (error) { if (request === labRequest) $('live-threshold-result').textContent = error.message; }
}

function updateCompare() {
  const runs = state.runs.filter(run => run.status === 'completed' && run.metrics);
  for (const [id, fallback] of [['compare-a', 0], ['compare-b', 1]]) {
    const select = $(id), previous = select.value;
    const options = runs.map(run => `<option value="${esc(run.id)}">${esc(run.model_name)} · ${esc(state.datasets.find(d => d.id === run.dataset)?.name || run.dataset)} · ${date(run.finished_at)}</option>`).join('');
    if (select.innerHTML !== options) { select.innerHTML = options; select.value = runs.some(run => run.id === previous) ? previous : (runs[fallback]?.id || runs[0]?.id || ''); }
  }
  const a = runs.find(run => run.id === $('compare-a').value), b = runs.find(run => run.id === $('compare-b').value);
  if (!a || !b) { $('compare-table').innerHTML = '<p>Karşılaştırma için sonuç bekleniyor.</p>'; return; }
  if (a.dataset !== b.dataset) { $('compare-table').innerHTML = '<p>Farklı veri kümelerinin veya farklı test dönemlerinin metrikleri doğrudan karşılaştırılamaz. Aynı seçeneğe ait iki çalışma seçin.</p>'; return; }
  const metrics = [['Precision','precision',true],['Recall','recall',true],['F1','f1_score',true],['PR-AUC','pr_auc_average_precision',true],['ROC-AUC','roc_auc',true],['Yanlış alarm','false_positives',false],['Kaçırılan fraud','false_negatives',false]];
  $('compare-table').innerHTML = `<table><thead><tr><th>Metrik</th><th>${esc(a.model_name)}</th><th>${esc(b.model_name)}</th><th>Fark (B - A)</th></tr></thead><tbody>${metrics.map(([label,key,ratio]) => {const av=a.metrics[key], bv=b.metrics[key]; const difference = Number.isFinite(av) && Number.isFinite(bv) ? (ratio ? `${((bv-av)*100).toFixed(1)} puan` : number(bv-av)) : '—'; return `<tr><td>${label}</td><td>${ratio?pct(av):number(av)}</td><td>${ratio?pct(bv):number(bv)}</td><td>${difference}</td></tr>`;}).join('')}</tbody></table>`;
}

function metricTable(title, metrics) {
  if (!metrics) return `<div><h4>${title}</h4><p class="field-note">Kayıtlı metrik yok.</p></div>`;
  const keys = [['Precision','precision'],['Recall','recall'],['F1','f1_score'],['PR-AUC','pr_auc_average_precision'],['ROC-AUC','roc_auc']];
  return `<div><h4>${title}</h4><div class="detail-metrics">${keys.map(([label,key])=>`<span>${label}<b>${pct(metrics[key])}</b></span>`).join('')}</div></div>`;
}

function historyChart(history) {
  if (!history) return '<p class="field-note">Eğitim geçmişi bulunamadı.</p>';
  let values = [];
  if (Array.isArray(history)) values = history.map(row => Number(row.validation_pr_auc));
  else { const validation = history.validation || {}; values = validation.aucpr || validation['auc-pr'] || []; }
  values = values.map(Number).filter(Number.isFinite);
  if (!values.length) return '<p class="field-note">Kaydedilmiş validation PR-AUC grafiği yok.</p>';
  const sample = values.filter((_, i) => i % Math.max(1, Math.ceil(values.length / 80)) === 0);
  const points = sample.map((value,i)=>`${i*100/Math.max(1,sample.length-1)},${100-Math.max(0,Math.min(1,value))*100}`).join(' ');
  return `<div class="history-chart"><svg viewBox="0 0 100 105" preserveAspectRatio="none" role="img" aria-label="Validation PR-AUC eğitim grafiği"><polyline points="${points}" fill="none" stroke="#39e6c3" stroke-width="1.5" vector-effect="non-scaling-stroke"/></svg><span>Validation PR-AUC · ${values.length} adım · son ${pct(values.at(-1))}</span></div>`;
}

let analysisRequest = 0;
async function showDetail(id) {
  state.detailId = id; state.analysis = null; analysisRequest++;
  try {
    const data = await api(`/api/detail?id=${encodeURIComponent(id)}`);
    if (state.detailId !== id) return;
    const run = data.run, m = run.metrics || {};
    $('detail-title').textContent = `${run.model_name} · ${date(run.finished_at || run.started_at || run.created_at)}`;
    const max = Math.max(0,...data.importance.map(item=>Number(item.gain)));
    const importance = data.importance.length ? data.importance.map(item=>`<div class="rank-item"><span>${esc(item.feature)}</span><b>${Number(item.gain).toFixed(3)}</b><i><em style="width:${max ? Number(item.gain)/max*100 : 0}%;background:#39e6c3"></em></i></div>`).join('') : '<p class="field-note">Bu çalışma için global özellik önemi mevcut değil.</p>';
    const importanceLabel = ({gain:'XGBoost gain',impurity:'Random Forest impurity azalması',absolute_standardized_coefficient:'Standartlaştırılmış katsayı mutlak değeri',catboost:'CatBoost özellik önemi',lightgbm_gain:'LightGBM gain'})[data.importance_kind] || 'Model özeti';
    $('detail-body').innerHTML = `<div class="detail-top"><p>${esc(run.legacy?'Önceki sonuç · gösterilen tarih dosya değiştirilme tarihidir.':`Başlangıç: ${date(run.started_at)} · Bitiş: ${date(run.finished_at)}`)}</p><p>Veri: ${esc(run.dataset)} · Durum: ${esc(statuses[run.status]||run.status)}</p><p>Seçilen parametreler: ${esc(run.parameters ? JSON.stringify(run.parameters) : 'Kayıtlı değil')}</p><details><summary>Kaydedilmiş model yapılandırması</summary><pre class="configuration">${esc(JSON.stringify(data.configuration || {},null,2))}</pre></details>${!run.legacy?`<button class="link-button" data-open-log="${esc(run.id)}">Eğitim logunu aç →</button>`:''}</div><div class="detail-columns">${metricTable('Validation',data.validation)}${metricTable('Test',run.metrics)}</div><div class="detail-columns"><div><h4>Test confusion matrix</h4><div class="matrix-grid"><span>Gerçek / Tahmin</span><span>Normal</span><span>Fraud</span><span>Normal</span><b>${number(m.true_negatives)}</b><b>${number(m.false_positives)}</b><span>Fraud</span><b>${number(m.false_negatives)}</b><b>${number(m.true_positives)}</b></div></div><div><h4>Eğitim geçmişi</h4>${historyChart(data.history)}</div></div><div><h4>Özellik önemi <small>(${esc(importanceLabel)}, ilk 20)</small></h4>${run.model==='graphsage'?'<p class="field-note">GraphSAGE, düğümler için sabit giriş kullanır; işlem özellikleri ve geçmiş graph komşuluklarıyla öğrenir. Aşağıda XGBoost gain değerleri yerine gerçek test tahminlerinin hata dağılımı incelenebilir.</p>':'<p class="field-note">Bu küresel model özetidir; tek bir işlemin karar gerekçesi değildir. Farklı yöntemlerin önem değerleri doğrudan karşılaştırılamaz.</p>'}<div class="importance-list">${importance}</div></div>`;
    $('detail-body').querySelector('[data-open-log]')?.addEventListener('click', () => { state.selected = id; location.hash='train'; renderJob(); });
    if (run.model === 'risk_rules') $('detail-body').insertAdjacentHTML('afterbegin', `<p class="field-note">Bu çalışma göreli risk skoru kullanır; skor kalibre edilmiş fraud olasılığı değildir. Eşik: ${m.threshold_source === 'manual' ? 'elle belirlendi' : 'doğrulamada seçildi'}.</p>`);
    if (run.model === 'fixed_rules') $('detail-body').insertAdjacentHTML('afterbegin', `<p class="field-note">Politika v${m.policy_version ?? data.configuration?.version ?? 1}. Eğitim yapılmadı. Kurallar ve %60 eşik sabit; etiketler yalnızca tahmin sonrası değerlendirmede okundu. Skor fraud olasılığı değildir. Uygulanabilir kuralı olmayan ${number(m.insufficient_evidence_rows)} işlem de metriklere alarm verilmemiş olarak dahildir.${m.limited_graph_evidence_rows ? ` ${number(m.limited_graph_evidence_rows)} işlemde yalnızca sınırlı grafik kanıtı var; bunlar sabit %60 eşikte alarm üretmez ve metriklere dahildir. Alarm olmaması işlemin meşru olduğu anlamına gelmez.` : ''}</p>`);
    if (m.independent_final_test === false) $('detail-body').insertAdjacentHTML('afterbegin', '<p class="field-note">Bu sonuç geliştirme karşılaştırmasıdır; bağımsız final test değildir.</p>');
    const threshold = Number(m.decision_threshold ?? m.frozen_validation_threshold ?? data.validation?.decision_threshold ?? 0.5);
    $('analysis-threshold').value = Math.max(0,Math.min(1,threshold));
    $('analysis-threshold-value').value = Number($('analysis-threshold').value).toFixed(6);
    if (data.predictions_available) await updateAnalysis();
    else $('analysis-result').innerHTML = '<p>Bu çalışma için işlem bazlı tahminler kaydedilmemiş. Gerçek eşik ve hata analizi yeni dashboard eğitimlerinde kullanılabilir.</p>';
    $('run-detail').scrollIntoView({behavior:'smooth',block:'start'});
  } catch (error) { $('detail-body').textContent = error.message; }
}

async function updateAnalysis() {
  if (!state.detailId) return;
  const id = state.detailId, threshold = Number($('analysis-threshold').value);
  const request = ++analysisRequest;
  $('analysis-threshold-value').value = threshold.toFixed(6);
  const query = new URLSearchParams({id, threshold});
  for (const key of ['type','error','min_amount','max_amount','min_step','max_step']) { const value = $(`analysis-${key}`).value; if (value !== '') query.set(key, value); }
  try { const data = await api(`/api/analysis?${query}`); if (request !== analysisRequest) return; state.analysis = data; renderAnalysis(); }
  catch (error) { if (request === analysisRequest) { state.analysis = null; $('analysis-result').textContent = error.message; } }
}

function renderAnalysis() {
  const data = state.analysis; if (!data) return;
  const rows = data.groups[$('analysis-group').value];
  $('analysis-result').innerHTML = `<div class="analysis-summary">${[['Precision',pct(data.precision)],['Recall',pct(data.recall)],['F1',pct(data.f1)],['Yanlış alarm',number(data.fp)],['Kaçırılan fraud',number(data.fn)]].map(([label,value])=>`<span>${label}<b>${value}</b></span>`).join('')}</div><div class="table-scroll"><table><thead><tr><th>Grup</th><th>İşlem</th><th>Fraud</th><th>Yanlış alarm</th><th>Kaçırılan fraud</th></tr></thead><tbody>${rows.map(row=>`<tr><td>${esc(row.name)}</td><td>${number(row.total)}</td><td>${number(row.fraud)}</td><td>${number(row.fp)}</td><td>${number(row.fn)}</td></tr>`).join('')}</tbody></table></div><h4>Hatalı işlemler <small>(ilk 50; test satır numarası sıfırdan başlar)</small></h4><div class="table-scroll"><table><thead><tr><th>Test satırı</th><th>Tür</th><th>Adım</th><th>Tutar</th><th>Skor</th><th>Hata</th></tr></thead><tbody>${data.cases.map(row=>`<tr><td>${number(row.row)}</td><td>${esc(row.type)}</td><td>${number(row.step)}</td><td>${number(row.amount)}</td><td>${pct(row.probability)}</td><td>${row.outcome === 'fp' ? 'Yanlış alarm' : 'Kaçırılan fraud'}</td></tr>`).join('') || '<tr><td colspan="6">Bu filtrede hata bulunamadı.</td></tr>'}</tbody></table></div>`;
}

function renderData() {
  const dataset = $('data-dataset').value, elliptic = dataset.startsWith('elliptic');
  const descriptions = {
    paysim:['Full ve diğer bakiye kullanan modeller: işlem öncesi ve sonrası bakiye.', 'No-balance, Behavioral ve Graph: farklı işlem ve geçmiş ilişki alanları.', 'Ortak risk algoritması: tutar, işlem türü ve göndericinin işlem öncesi bakiyesi.'],
    ieee_cis:['İşlem, kart ve e-posta alanları; genişletilmiş model ayrıca V ve identity alanları.', 'Graph modelleri kart ve cihaz/alan adı göstergelerinden ilişkiler kurar.', 'Ortak risk algoritması: işlem türü, sayısal tutar, mesafe, C ve D alanları.'],
    elliptic:['Yalnızca etiketli işlemler fraud oranı hesabına katılır; etiketsizler ayrı gösterilir.', '93 yerel özellik kullanılır. Graph modelleri aynı dönemin tamamlanmış grafiğini kullanır.', 'Ortak risk algoritması graph bağlantılarını kullanmaz.']
  };
  $('dataset-features').innerHTML = descriptions[elliptic ? 'elliptic' : dataset].map(text => `<li><span>✓</span>${esc(text)}</li>`).join('');
  $('split-cards').innerHTML = state.splits.length ? state.splits.map(row => `<article class="metric"><span>${esc(row.split)}</span><strong>${number(row.transaction_count)}</strong><small>${number(row.fraud_count)} ${elliptic ? 'yasa dışı' : 'fraud'} · ${row.fraud_rate_percent == null ? '—' : `${esc(row.fraud_rate_percent)}%`} ${elliptic ? 'etiketlilerde' : 'oran'}${row.unknown_count ? ` · ${number(row.unknown_count)} etiketsiz` : ''}</small></article>`).join('') : '<p>Bu veri kümesinin ayrım bilgisi bulunamadı.</p>';
  let rows = state.timeline;
  if (dataset === 'paysim') {
    const buckets = new Map();
    for (const row of rows) { const step = Math.floor(Number(row.step) / 24) * 24; buckets.set(step, (buckets.get(step) || 0) + Number(row.fraud_count)); }
    rows = [...buckets].map(([step, fraud_count]) => ({step, fraud_count}));
  }
  $('timeline-label').textContent = dataset === 'ieee_cis' ? 'Göreli gün' : dataset === 'paysim' ? '24 adımlık aralıklar' : 'Zaman adımı';
  $('timeline-note').textContent = elliptic ? 'Grafik yalnızca etiketli yasa dışı işlemleri sayar. Etiketsiz işlemler normal sayılmaz.' : dataset === 'ieee_cis' ? 'Günler başlangıcı bilinmeyen TransactionDT değerinden hesaplanır; takvim tarihi değildir.' : 'Her çubuk 24 zaman adımındaki fraud sayısını toplar.';
  const max = Math.max(1,...rows.map(row => Number(row.fraud_count)));
  $('timeline-chart').innerHTML = rows.length ? rows.map(row => `<i class="timeline-bar" title="${esc(row.step)}: ${number(row.fraud_count)} ${elliptic ? 'yasa dışı' : 'fraud'}" style="height:${Number(row.fraud_count) ? Math.max(2,Number(row.fraud_count)/max*100) : 0}%;${Number(row.fraud_count) ? '' : 'min-height:0'}"></i>`).join('') : '<p>Bu veri kümesi için zaman bilgisi bulunamadı.</p>';
}

let dataRequest = 0;
let dataLoaded = false;
async function loadData() {
  const request = ++dataRequest, dataset = $('data-dataset').value;
  $('split-cards').innerHTML = '<p>Veri dağılımı yükleniyor...</p>';
  try {
    const data = await api(`/api/data?dataset=${encodeURIComponent(dataset)}`);
    if (request !== dataRequest) return;
    state.splits = data.splits; state.timeline = data.timeline; renderData();
  } catch (error) { if (request === dataRequest) $('split-cards').textContent = error.message; }
}

const parameterHelp = {
  rounds: 'En fazla kaç boosting turu çalıştırılacağını belirler. Daha çok tur eğitimi uzatabilir; early stopping daha erken durdurabilir.',
  early_stopping: 'Doğrulama performansı bu kadar tur boyunca iyileşmezse eğitim durur. En iyi doğrulama turu kullanılır.',
  max_depth: 'Karar ağaçlarının en fazla kaç seviyeye dallanacağını belirler. Yüksek değer karmaşık ilişkileri öğrenebilir, ancak aşırı öğrenme ve bellek kullanımını artırabilir.',
  learning_rate: 'Her boosting turunun modele katkısını belirler. Küçük değerler genellikle daha fazla tur gerektirir; yüksek değer öğrenmeyi kararsızlaştırabilir.',
  epochs: 'GraphSAGE eğitim verisinin üzerinden en fazla kaç kez geçileceğini belirler. Doğrulama sonucu iyileşmezse early stopping daha erken durdurabilir.',
  batch_size: 'Her eğitim adımında işlenecek işlem sayısıdır. Büyük değer daha fazla bellek kullanır; küçük değer daha fazla adım gerektirir.',
  hidden_dim: 'GraphSAGE düğüm temsilinin boyutudur. Daha büyük boyut model kapasitesini, işlem ve bellek maliyetini artırır.',
  max_iter: 'Lojistik regresyonun çözüm için yapabileceği en fazla optimizasyon adımıdır. Yakınsamazsa daha yüksek bir değer deneyin.',
  trees: 'Random Forest içindeki karar ağacı sayısıdır. Daha fazla ağaç genellikle daha fazla eğitim süresi ve bellek kullanır.',
  min_samples_leaf: 'Her ağaç yaprağında bulunması gereken en az eğitim örneği sayısıdır. Yüksek değer modeli daha sade tutabilir.'
};
function input(id,label,value,min,max,step='1') { return `<div class="parameter-field"><div class="field-heading"><label for="${id}">${label}</label><details class="field-help"><summary aria-label="${esc(label)} hakkında bilgi">i</summary><div><strong>${esc(label)}</strong><p>${esc(parameterHelp[id])}</p></div></details></div><input id="${id}" type="number" value="${value}" min="${min}" max="${max}" step="${step}" required></div>`; }
function setupHelp() {
  const form = $('training-form');
  const closeOthers = current => form.querySelectorAll('.field-help[open]').forEach(help => { if (help !== current) help.open = false; });
  form.addEventListener('pointerover', event => {
    const help = event.target.closest('.field-help');
    if (event.pointerType === 'mouse' && help && !help.contains(event.relatedTarget)) {
      closeOthers(help);
      help.open = true;
    }
  });
  form.addEventListener('pointerout', event => {
    const help = event.target.closest('.field-help');
    if (event.pointerType === 'mouse' && help && !help.contains(event.relatedTarget) && !help.querySelector('summary').matches(':focus-visible')) help.open = false;
  });
  form.addEventListener('focusin', event => {
    const help = event.target.closest('.field-help');
    if (help && event.target.matches(':focus-visible')) { closeOthers(help); help.open = true; }
  });
  form.addEventListener('focusout', event => {
    const help = event.target.closest('.field-help');
    if (help && !help.contains(event.relatedTarget)) help.open = false;
  });
  form.addEventListener('click', event => {
    if (event.detail && event.target.closest('.field-help summary') && matchMedia('(hover: hover)').matches) event.preventDefault();
  });
  document.addEventListener('pointerdown', event => {
    if (!event.target.closest('.field-help')) closeOthers(null);
    else if (event.pointerType !== 'mouse') closeOthers(event.target.closest('.field-help'));
  });
  document.addEventListener('keydown', event => { if (event.key === 'Escape') closeOthers(null); });
}
function updateFields() {
  const model = $('model-select').value, rules = ['risk_rules','fixed_rules'].includes(model), ellipticGnn = ['elliptic_graphsage','elliptic_gcn','elliptic_gat'].includes(model), sage = ['graphsage','ieee_graphsage'].includes(model) || ellipticGnn, logistic = ['ieee_logistic','paysim_logistic','elliptic_logistic'].includes(model), forest = ['ieee_forest','paysim_forest','elliptic_forest'].includes(model), cpuOnly = rules || logistic || forest || ['ieee_catboost','ieee_lightgbm','ieee_lightgbm_extended','paysim_catboost','paysim_lightgbm','elliptic_catboost','elliptic_lightgbm'].includes(model);
  $('device').innerHTML = (sage ? '<option value="auto">Otomatik</option>' : '') + '<option value="cpu">CPU</option>' + (cpuOnly ? '' : '<option value="cuda">CUDA / GPU</option>');
  $('parameter-fields').innerHTML = rules ? '' : sage ? input('epochs','Epoch',10,1,100)+(ellipticGnn ? '' : input('batch_size','Batch size',512,16,4096))+input('hidden_dim','Hidden dimension',64,8,512) : logistic ? input('max_iter','Max iterations',300,1,5000) : forest ? input('trees','Ağaç sayısı',100,1,500)+input('max_depth','Max depth',12,1,30)+input('min_samples_leaf','Min samples leaf',5,1,1000) : input('rounds','Boosting rounds',1500,1,10000)+input('early_stopping','Early stopping',100,1,1000)+input('max_depth','Max depth',6,1,20)+input('learning_rate','Learning rate',0.05,0.001,1,0.001);
  const notes = {full:'Ham işlem ve bakiye alanları; time_splits.',no_balance:'Bakiye içermeyen işlem alanları; time_splits.',behavioral:'Önceden hazırlanmış behavioral_features.',graph:'Hizalanmış behavioral_features ve graph_features.',graphsage:'Önceden hazırlanmış graphsage_data; izole GNN ortamı gerekir.',ieee_xgboost:'IEEE-CIS işlem ve kart özellikleri; zamansal holdout.',ieee_logistic:'Dengeli lojistik regresyon; eksik değer ve ölçekleme yalnızca eğitim verisinde öğrenilir.',ieee_forest:'Dengeli Random Forest; eksik değer doldurma yalnızca eğitim verisinde öğrenilir.'};
  Object.assign(notes, {ieee_behavioral:'Kart göstergesinin geçmiş işlem sayısı ve tutarı ile XGBoost.', ieee_graph:'Kart ile cihaz veya e-posta alan adı ilişkilerinin geçmiş sayıları ile XGBoost.', ieee_graphsage:'Kart ve cihaz veya e-posta alan adı düğümlerinde zamansal GraphSAGE; izole GNN ortamı gerekir. Bunlar kesin kişi kimliği değildir.', ieee_catboost:'Kategorik işlem alanlarını kullanan CatBoost; CPU, doğrulamada ROC-AUC ile erken durdurma.', ieee_lightgbm:'Kategorik işlem alanlarını kullanan LightGBM; CPU, doğrulamada PR-AUC ile erken durdurma.'});
  Object.assign(notes, {paysim_logistic:'Dengeli lojistik regresyon; işlem ve işlem öncesi/sonrası bakiye alanları.', paysim_forest:'Dengeli Random Forest; işlem ve işlem öncesi/sonrası bakiye alanları. Bellek kullanımı yüksek olabilir.', paysim_catboost:'İşlem ve işlem öncesi/sonrası bakiye alanları; doğrulamada ROC-AUC ile erken durdurma.', paysim_lightgbm:'İşlem ve işlem öncesi/sonrası bakiye alanları; doğrulamada PR-AUC ile erken durdurma.'});
  notes.ieee_lightgbm_extended = 'V alanları, identity, cihaz ve yalnızca geçmiş işlemlere dayalı kart özellikleri; CPU ve yüksek RAM gerektirir.';
  notes.risk_rules = 'Eğitimdeki normal ve fraud örneklerinden özellik bazında risk kanıtı çıkarır. Eşik doğrulamada F1 ile otomatik seçilir; slider farklı eşikleri inceler. Skor fraud olasılığı değildir.';
  notes.fixed_rules = 'Eğitimsiz sabit kurallar; etiket, dağılım, sınıf oranı veya validation-F1 eşiği öğrenmez. Eşik %60. V3, ilişkili kuralları grup içinde birleştirir; bakiye boşaltma, geçmiş olay sayıları ve eşleşme bayraklarını inceler. İlk gözlemi hesap yaşı saymaz. Her dataset aynı politikayı kullanır. Etiketler yalnızca tahmin sonrası performans ölçümü içindir.';
  if (model === 'fixed_rules' && $('dataset-select').value === 'ieee_cis') notes.fixed_rules += ' IEEE-CIS için kart/adres/e-posta ve varsa cihaz geçmişi kullanılır. Bunlar doğrulanmış müşteri kimliği değildir; mevcut deneyler güvenilir fraud tespiti göstermemektedir.';
  if (model === 'fixed_rules' && $('dataset-select').value.startsWith('elliptic')) notes.fixed_rules += ' Elliptic için yalnızca sınırlı grafik kanıtı vardır. Zincir veya yüksek bağlantı sayısı tek başına fraud kararı üretmez. Bu ayar fraud tespitini çözmez; kaçırılan işlemler metriklere dahildir.';
  $('start-training').textContent = model === 'fixed_rules' ? 'Tahmin ve değerlendirmeyi başlat' : 'Eğitimi başlat';
  if (model.startsWith('elliptic_')) notes[model] = ($('dataset-select').value === 'elliptic_pre' ? '43 öncesi: eğitim 1–28, doğrulama 29–34, test 35–42.' : 'Stres testi: eğitim 1–34, doğrulama 35–42, test 43–49.') + ' Yalnızca etiketli işlemler değerlendirilir. Graph modelleri aynı dönem grafiğinin tamamını kullanır; çevrim dışıdır.';
  if (['ieee_catboost','paysim_catboost','elliptic_catboost'].includes(model)) $('max_depth').max = 16;
  $('dataset-note').textContent = notes[$('model-select').value];
  const dataset = state.datasets.find(item => item.id === $('dataset-select').value);
  if (dataset && !dataset.ready) $('dataset-note').textContent += dataset.id.startsWith('elliptic') ? ' Üç Elliptic CSV dosyası datasets/eliptic altında gerekli.' : ' Dosya henüz yok: datasets/ieee_cis/train_transaction.csv.';
}

function updateDatasetModels() {
  const dataset = $('dataset-select').value, previous = $('model-select').value;
  const models = state.models.filter(model => model.dataset === dataset || model.datasets?.includes(dataset));
  $('model-select').innerHTML = models.map(model => `<option value="${esc(model.id)}">${esc(model.name)}</option>`).join('');
  if (models.some(model => model.id === previous)) $('model-select').value = previous;
  updateFields();
  $('start-training').disabled = state.starting || !state.datasets.find(item => item.id === dataset)?.ready;
  $('start-risk-all').disabled = state.starting;
}

let lastCpu = null;
async function renderJob() {
  const jobs = state.runs.filter(r => !r.legacy);
  $('job-select').innerHTML = '<option value="">Çalışma seçin</option>' + jobs.map(r => `<option value="${esc(r.id)}">${esc(r.model_name)} · ${esc(statuses[r.status] || r.status)} · ${date(r.started_at || r.created_at)}</option>`).join('');
  $('job-select').value = state.selected || '';
  const run = state.runs.find(r => r.id === state.selected);
  if (!run) {
    $('cancel-training').hidden = true; $('log-title').textContent = 'Bir çalışma seçin';
    $('job-status').textContent = 'Bekliyor'; $('job-status').className = 'status-pill';
    $('job-system').textContent = ''; $('job-details').textContent = ''; $('job-log').textContent = 'Henüz çalışma seçilmedi.';
    return;
  }
  $('log-title').textContent = `${run.model_name} · ${run.id}`;
  $('job-status').textContent = statuses[run.status] || run.status;
  $('job-status').className = `status-pill ${run.status}`;
  $('job-details').textContent = `Başlangıç: ${date(run.started_at || run.created_at)} · Bitiş: ${date(run.finished_at)}\nAyarlar: ${JSON.stringify(run.parameters || {})}${run.error ? '\nHata: ' + run.error : ''}`;
  $('cancel-training').hidden = !['running','queued'].includes(run.status);
  try {
    const system = await api(`/api/system?id=${encodeURIComponent(run.id)}`);
    if (state.selected !== run.id) return;
    let cpu = '—';
    const now = performance.now();
    if (lastCpu && lastCpu.id === run.id && system.cpu_seconds != null && system.cpu_seconds >= lastCpu.value) cpu = `${Math.round((system.cpu_seconds-lastCpu.value)*100000/(now-lastCpu.time))}%`;
    if (system.cpu_seconds != null) lastCpu = {id:run.id,value:system.cpu_seconds,time:now};
    const elapsed = system.elapsed_seconds == null ? '—' : `${Math.floor(system.elapsed_seconds/60)} dk ${Math.floor(system.elapsed_seconds%60)} sn`;
    const memory = system.memory_bytes == null ? '—' : `${(system.memory_bytes/1048576).toFixed(0)} MB`;
    const gpu = system.gpu_memory_used_mb == null ? '—' : `${system.gpu_memory_used_mb} / ${system.gpu_memory_total_mb} MB`;
    const progress = system.progress == null ? 'Belirsiz' : `%${(system.progress*100).toFixed(1)} (üst sınıra göre)`;
    const eta = system.progress > 0 && system.progress < 1 && system.elapsed_seconds > 0 ? ` · yaklaşık ${Math.ceil(system.elapsed_seconds*(1-system.progress)/system.progress/60)} dk kalan (erken durma hariç)` : '';
    $('job-system').textContent = `Geçen süre: ${elapsed} · CPU: ${cpu} · İşlem belleği: ${memory} · GPU bellek (toplam): ${gpu}\nİlerleme: ${progress}${eta}`;
  } catch { if (state.selected === run.id) $('job-system').textContent = 'Sistem bilgisi alınamadı.'; }
  try { const data = await api(`/api/log?id=${encodeURIComponent(run.id)}`); if (state.selected === run.id) $('job-log').textContent = data.log || 'Çalışma başlatılıyor...'; }
  catch (error) { if (state.selected === run.id) $('job-log').textContent = error.message; }
}

async function refresh() {
  try {
    state.runs = (await api('/api/runs')).runs;
    const active = state.runs.find(r => ['running','queued'].includes(r.status));
    $('start-training').disabled = state.starting || !state.datasets.find(item => item.id === $('dataset-select').value)?.ready;
    $('start-risk-all').disabled = state.starting;
    if (!state.selected && active) state.selected = active.id;
    renderOverview(); renderModels(); await renderJob();
  } catch (error) { $('global-error').hidden = false; $('global-error').textContent = error.message; }
}

async function startAllRisk() {
  if (state.starting) return;
  state.starting = true;
  $('start-training').disabled = true; $('start-risk-all').disabled = true;
  const started = [], failed = [];
  try {
    for (const id of ['paysim', 'ieee_cis', 'elliptic_pre', 'elliptic']) {
      const dataset = state.datasets.find(item => item.id === id);
      const name = dataset?.name || id;
      $('form-message').textContent = `${name} başlatılıyor...`;
      if (!dataset?.ready) { failed.push(`${name}: veri hazır değil`); continue; }
      try {
        const run = await api('/api/runs', {method:'POST', headers:{'Content-Type':'application/json','X-Dashboard-Token':state.token}, body:JSON.stringify({model:'risk_rules', dataset:id, parameters:{device:'cpu'}})});
        started.push(name); state.selected = run.id;
      } catch (error) { failed.push(`${name}: ${error.message}`); }
    }
    $('form-message').textContent = `${started.length} çalışma başlatıldı.${failed.length ? ` Başlatılamayanlar: ${failed.join('; ')}` : ''}`;
    await refresh();
  } finally {
    state.starting = false;
    $('start-training').disabled = !state.datasets.find(item => item.id === $('dataset-select').value)?.ready;
    $('start-risk-all').disabled = false;
  }
}

async function start() {
  try {
    const [session, data] = await Promise.all([api('/api/session'),api('/api/data')]);
    state.token = session.token; state.models = session.models.map(model => ({...model, dataset:model.dataset || 'paysim'})); state.datasets = session.datasets.map(dataset => ({...dataset, ready:dataset.ready ?? true})); state.splits = data.splits; state.timeline = data.timeline;
    $('history-model').innerHTML += state.models.map(model => `<option value="${esc(model.id)}">${esc(model.name)}</option>`).join('');
    $('dataset-select').innerHTML = session.datasets.map(data => `<option value="${esc(data.id)}">${esc(data.name)}</option>`).join('');
    $('data-dataset').innerHTML = session.datasets.map(data => `<option value="${esc(data.id)}">${esc(data.name)}</option>`).join('');
    updateDatasetModels(); setupHelp(); renderData(); screen();
    $('model-select').addEventListener('change', updateFields);
    $('dataset-select').addEventListener('change', updateDatasetModels);
    $('data-dataset').addEventListener('change', loadData);
    $('overview-dataset').addEventListener('change', () => { renderOverview(); renderModels(); });
    $('scorecard-dataset').addEventListener('change', renderModels);
    $('live-threshold-run').addEventListener('change', syncThresholdLab);
    $('live-threshold').addEventListener('input', () => {
      labRequest++; clearTimeout(labTimer);
      $('live-threshold-value').value = Number($('live-threshold').value).toFixed(6);
      labTimer = setTimeout(updateThresholdLab, 200);
    });
    $('job-select').addEventListener('change', event => { state.selected = event.target.value || null; renderJob(); });
    $('history-model').addEventListener('change', renderModels); $('history-status').addEventListener('change', renderModels);
    $('compare-a').addEventListener('change', updateCompare); $('compare-b').addEventListener('change', updateCompare);
    let analysisTimer;
    $('analysis-threshold').addEventListener('input', () => { $('analysis-threshold-value').value = Number($('analysis-threshold').value).toFixed(6); clearTimeout(analysisTimer); analysisTimer = setTimeout(updateAnalysis, 200); });
    $('analysis-group').addEventListener('change', renderAnalysis);
    for (const key of ['type','error','min_amount','max_amount','min_step','max_step']) $(`analysis-${key}`).addEventListener('change', updateAnalysis);
    window.addEventListener('hashchange', screen);
    $('cancel-training').addEventListener('click', async () => {
      if (!state.selected || !confirm('Bu eğitimi durdurmak istiyor musun?')) return;
      try { await api('/api/cancel', {method:'POST',headers:{'Content-Type':'application/json','X-Dashboard-Token':state.token},body:JSON.stringify({id:state.selected})}); await refresh(); }
      catch (error) { $('form-message').textContent = error.message; }
    });
    $('training-form').addEventListener('submit', async event => {
      event.preventDefault(); if (state.starting) return; state.starting = true; $('start-training').disabled = true; $('start-risk-all').disabled = true; $('form-message').textContent = 'Eğitim başlatılıyor...';
      const ellipticGnn = ['elliptic_graphsage','elliptic_gcn','elliptic_gat'].includes($('model-select').value), sage = ['graphsage','ieee_graphsage'].includes($('model-select').value) || ellipticGnn;
      const model = $('model-select').value;
      if (model === 'fixed_rules') $('form-message').textContent = 'Tahmin ve değerlendirme başlatılıyor...';
      const keys = ['risk_rules','fixed_rules'].includes(model) ? [] : sage ? (ellipticGnn ? ['epochs','hidden_dim'] : ['epochs','batch_size','hidden_dim']) : ['ieee_logistic','paysim_logistic','elliptic_logistic'].includes(model) ? ['max_iter'] : ['ieee_forest','paysim_forest','elliptic_forest'].includes(model) ? ['trees','max_depth','min_samples_leaf'] : ['rounds','early_stopping','max_depth','learning_rate'];
      const parameters = {device:$('device').value}; keys.forEach(key => parameters[key] = Number($(key).value));
      try {
        const run = await api('/api/runs', {method:'POST', headers:{'Content-Type':'application/json','X-Dashboard-Token':state.token}, body:JSON.stringify({model:$('model-select').value,dataset:$('dataset-select').value,parameters})});
        state.selected = run.id; $('form-message').textContent = model === 'fixed_rules' ? 'Sabit kurallarla çalışma başlatıldı; eğitim yapılmıyor.' : 'Eğitim başlatıldı.'; await refresh();
      } catch (error) { $('form-message').textContent = error.message; }
      finally { state.starting = false; $('start-training').disabled = !state.datasets.find(item => item.id === $('dataset-select').value)?.ready; $('start-risk-all').disabled = false; }
    });
    $('start-risk-all').addEventListener('click', startAllRisk);
    await refresh(); setInterval(refresh, 4000);
  } catch (error) { $('global-error').hidden = false; $('global-error').textContent = `${error.message} Proje kökünde python dashboard/server.py çalıştırın.`; screen(); }
}
start();
