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

const elements=Object.fromEntries(['history-model','history-status','history-page-size','history-table','history-prev','history-next','history-page-info'].map(id=>[id,{value:'all',innerHTML:'',textContent:'',disabled:false}]));
elements['history-page-size'].value='10';
const state={historyPage:1,runs:Array.from({length:27},(_,i)=>({id:'run-'+i,model:i%2?'gcn':'xgboost',model_name:'Model',dataset:'paysim',status:i%3?'completed':'failed'}))};
let buttons=[],opened;
const context={state,$:id=>elements[id],number:String,esc:String,date:()=>'',pct:()=>'',statuses:{},showDetail:id=>opened=id,
 document:{querySelectorAll(){buttons=[...elements['history-table'].innerHTML.matchAll(/data-run="([^"]+)"/g)].map(m=>({dataset:{run:m[1]},addEventListener(_,callback){this.click=callback}}));return buttons;}}};
vm.createContext(context);
vm.runInContext(source.slice(source.indexOf('function renderHistory('),source.indexOf('let labRunId')),context);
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
console.log('Theme persistence, blocked storage, sidebar states and paginated history passed.');
