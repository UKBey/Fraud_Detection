const assert=require('assert'),fs=require('fs'),vm=require('vm');
const source=fs.readFileSync(__dirname+'/../web/app.js','utf8');
const html=fs.readFileSync(__dirname+'/../web/index.html','utf8');
const initial=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const appearance=source.slice(source.indexOf('function setTheme('),source.indexOf('function screen()'));
function appearanceContext({dark=false,mobile=false,stored={},blocked=false}={}) {
  const root={dataset:{}},memory=new Map(Object.entries(stored)),elements={};
  for (const id of ['theme-toggle','sidebar-toggle']) elements[id]={attrs:{},listeners:{},setAttribute(k,v){this.attrs[k]=v},addEventListener(k,v){this.listeners[k]=v}};
  const context={document:{documentElement:root,querySelector:()=>null},$:id=>elements[id],
    localStorage:{getItem(k){if(blocked)throw Error('blocked');return memory.get(k)??null},setItem(k,v){if(blocked)throw Error('blocked');memory.set(k,v)}},
    matchMedia:q=>({matches:q.includes('color-scheme')?dark:mobile})};
  vm.createContext(context);vm.runInContext(initial+appearance+'\nsetupAppearance();',context);
  return {context,root,memory,elements};
}
let view=appearanceContext({dark:true});
assert.equal(view.root.dataset.theme,'dark');assert.equal(view.root.dataset.sidebarCollapsed,'false');
assert.equal(view.elements['theme-toggle'].attrs['aria-pressed'],'true');
view.elements['theme-toggle'].listeners.click();view.elements['sidebar-toggle'].listeners.click();
assert.equal(view.root.dataset.theme,'light');assert.equal(view.root.dataset.sidebarCollapsed,'true');
assert.equal(view.elements['sidebar-toggle'].attrs['aria-expanded'],'false');
view=appearanceContext({dark:true,stored:Object.fromEntries(view.memory)});
assert.equal(view.root.dataset.theme,'light');assert.equal(view.root.dataset.sidebarCollapsed,'true');
view=appearanceContext({mobile:true,stored:{'fraud.sidebar-collapsed':'false'}});
assert.equal(view.root.dataset.sidebarCollapsed,'false');
assert.equal(appearanceContext({mobile:true}).root.dataset.sidebarCollapsed,'true');
view=appearanceContext({dark:true,blocked:true});
assert.doesNotThrow(()=>view.elements['theme-toggle'].listeners.click());
assert.doesNotThrow(()=>view.elements['sidebar-toggle'].listeners.click());

const headerIds=['date','f1_score','pr_auc_average_precision'].flatMap(key=>['history-heading-'+key,'history-sort-'+key]);
const elements=Object.fromEntries(['history-model','history-status','history-dataset','history-page-size','history-table','history-prev','history-next','history-page-info',...headerIds].map(id=>[id,{value:'all',innerHTML:'',textContent:'',disabled:false,attrs:{},setAttribute(k,v){this.attrs[k]=v}}]));
elements['history-page-size'].value='10';
const state={historyPage:1,historySort:'date-desc',runs:Array.from({length:27},(_,i)=>({id:'run-'+i,model:i%2?'gcn':'xgboost',model_name:'Model',dataset:'paysim',status:i%3?'completed':'failed',created_at:new Date(Date.UTC(2026,9,31)-i*1000).toISOString()}))};
let buttons=[],opened;
const context={state,$:id=>elements[id],number:String,esc:String,date:()=>'',pct:()=>'',statuses:{},showDetail:id=>opened=id,
 document:{querySelectorAll(){buttons=[...elements['history-table'].innerHTML.matchAll(/data-run="([^"]+)"/g)].map(m=>({dataset:{run:m[1]},addEventListener(_,callback){this.click=callback}}));return buttons;}}};
vm.createContext(context);
vm.runInContext(source.slice(source.indexOf('function renderHistory('),source.indexOf('function updateCompare()')),context);
context.renderHistory();assert.equal(buttons.length,10);assert.equal(buttons[0].dataset.run,'run-0');assert(elements['history-prev'].disabled);
state.historyPage=2;context.renderHistory();assert.equal(buttons[0].dataset.run,'run-10');buttons[0].click();assert.equal(opened,'run-10');
context.renderHistory();assert.equal(state.historyPage,2); // Polling keeps the current page.
state.historyPage=3;context.renderHistory();assert.equal(buttons.length,7);assert(elements['history-next'].disabled);
elements['history-status'].value='failed';context.renderHistory(true);assert.equal(state.historyPage,1);assert.equal(buttons.length,9);
elements['history-model'].value='gcn';context.renderHistory(true);assert.equal(buttons.length,4);
elements['history-model'].value='all';elements['history-status'].value='all';elements['history-page-size'].value='25';context.renderHistory(true);assert.equal(buttons.length,25);
state.historyPage=2;context.renderHistory();assert.equal(buttons.length,2);
elements['history-page-size'].value='50';context.renderHistory(true);assert.equal(buttons.length,27);
state.historyPage=999;state.runs=[];context.renderHistory();assert.equal(state.historyPage,1);assert(elements['history-next'].disabled&&elements['history-prev'].disabled);assert.equal(buttons.length,0);
state.runs=[
 {id:'none',dataset:'paysim',status:'running',started_at:'2026-10-31T12:00:00Z'},
 {id:'high',dataset:'paysim',status:'completed',finished_at:'2026-10-31T11:00:00Z',metrics:{f1_score:.9,pr_auc_average_precision:.3}},
 {id:'other',dataset:'ieee_cis',status:'completed',finished_at:'2026-10-31T10:00:00Z',metrics:{f1_score:.4,pr_auc_average_precision:.8}},
 {id:'zero',dataset:'paysim',status:'completed',finished_at:'2026-10-31T09:00:00Z',metrics:{f1_score:0,pr_auc_average_precision:0}},
 {id:'missing',dataset:'paysim',status:'failed',created_at:'2026-10-31T08:00:00Z',metrics:{f1_score:null,pr_auc_average_precision:null}}
];
const originalOrder=state.runs.map(r=>r.id);
const ids=()=>buttons.map(b=>b.dataset.run);
for (const [sort,expected] of Object.entries({
 'date-desc':['none','high','other','zero','missing'],
 'date-asc':['missing','zero','other','high','none'],
 'f1_score-desc':['high','other','zero','none','missing'],
 'f1_score-asc':['zero','other','high','none','missing'],
 'pr_auc_average_precision-desc':['other','high','zero','none','missing'],
 'pr_auc_average_precision-asc':['zero','high','other','none','missing']
})) {
 state.historySort=sort;context.renderHistory(true);assert.deepStrictEqual(ids(),expected);
}
assert.deepStrictEqual(state.runs.map(r=>r.id),originalOrder);
state.historyPage=2;
context.sortHistory('f1_score');assert.equal(state.historySort,'f1_score-desc');assert.equal(state.historyPage,1);assert.equal(ids()[0],'high');
assert.equal(elements['history-heading-f1_score'].attrs['aria-sort'],'descending');
assert.equal(elements['history-heading-date'].attrs['aria-sort'],'none');
assert(elements['history-sort-f1_score'].innerHTML.includes('↓'));
context.sortHistory('f1_score');assert.equal(state.historySort,'f1_score-asc');assert.equal(ids()[0],'zero');
assert.equal(elements['history-heading-f1_score'].attrs['aria-sort'],'ascending');
assert(elements['history-sort-f1_score'].innerHTML.includes('↑'));
context.sortHistory('pr_auc_average_precision');assert.equal(ids()[0],'other');
context.sortHistory('pr_auc_average_precision');assert.equal(ids()[0],'zero');
context.sortHistory('date');assert.equal(ids()[0],'none');
context.sortHistory('date');assert.equal(ids()[0],'missing');
elements['history-dataset'].value='ieee_cis';context.renderHistory(true);assert.deepStrictEqual(ids(),['other']);
elements['history-status'].value='failed';context.renderHistory(true);assert.equal(buttons.length,0);
elements['history-dataset'].value='paysim';context.renderHistory(true);assert.deepStrictEqual(ids(),['missing']);
console.log('Theme persistence, blocked storage, sidebar states and paginated history passed.');
