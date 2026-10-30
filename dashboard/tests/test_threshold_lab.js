const assert = require('assert');
const fs = require('fs');
const vm = require('vm');
const source = fs.readFileSync(__dirname + '/../web/app.js', 'utf8');
const functions = source.slice(source.indexOf("let labRunId ="), source.indexOf('function updateCompare()'));
const elements = Object.fromEntries(['live-threshold-run','scorecard-dataset','live-threshold','live-threshold-value','live-threshold-result'].map(id => [id, {value:'', innerHTML:'', textContent:'', disabled:false}]));
elements['scorecard-dataset'].value = 'paysim';
const state = {runs:[{id:'a', dataset:'paysim', model:'risk_rules', model_name:'Risk', status:'completed', metrics:{decision_threshold:0.8,pr_auc_average_precision:0.4}},
                     {id:'b', dataset:'ieee_cis', model:'risk_rules', model_name:'Risk', status:'completed', metrics:{decision_threshold:0.6,pr_auc_average_precision:0.3}}]};
const ctx = {state, $: id => elements[id], esc: String, date: () => 'date', pct: x => `${Number(x)*100}%`, number: String, URLSearchParams,
             api: async path => { const value = Number(new URLSearchParams(path.split('?')[1]).get('threshold')); return {precision:value,recall:1-value,f1:value,fp:3,fn:4}; }};
vm.createContext(ctx);
vm.runInContext(functions, ctx);
(async () => {
  ctx.syncThresholdLab();
  await new Promise(resolve => setImmediate(resolve));
  assert.strictEqual(elements['live-threshold-run'].value, 'a');
  assert.strictEqual(Number(elements['live-threshold'].value), 0.8);
  elements['live-threshold'].value = '0.25';
  await ctx.updateThresholdLab();
  assert(elements['live-threshold-result'].innerHTML.includes('25%'));
  ctx.syncThresholdLab();
  assert.strictEqual(elements['live-threshold'].value, '0.25');
  elements['scorecard-dataset'].value = 'ieee_cis';
  ctx.syncThresholdLab();
  await new Promise(resolve => setImmediate(resolve));
  assert.strictEqual(elements['live-threshold-run'].value, 'b');
  assert.strictEqual(Number(elements['live-threshold'].value), 0.6);
  console.log('live threshold controls OK');
})().catch(error => { console.error(error); process.exitCode = 1; });
