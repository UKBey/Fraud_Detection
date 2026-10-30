import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const source = readFileSync(new URL('../web/app.js', import.meta.url), 'utf8');
const setup = source.slice(source.indexOf('function setupHelp()'), source.indexOf('function updateFields()'));
const listeners = {};
const help = {open:false, contains: target => target === help, querySelector: () => ({matches: () => false})};
const form = {addEventListener: (event, handler) => { listeners[`form:${event}`] = handler; },
              querySelectorAll: () => help.open ? [help] : []};
const document = {addEventListener: (event, handler) => { listeners[`document:${event}`] = handler; }};
const target = {closest: () => help, matches: () => true};
vm.runInNewContext(`${setup}\nsetupHelp();`, {$: () => form, document, matchMedia: () => ({matches: true})});
listeners['form:pointerover']({target, relatedTarget:null, pointerType:'mouse'});
assert.equal(help.open, true);
listeners['form:pointerout']({target, relatedTarget:null, pointerType:'mouse'});
assert.equal(help.open, false);
listeners['form:focusin']({target});
assert.equal(help.open, true);
listeners['document:keydown']({key:'Escape'});
assert.equal(help.open, false);
help.open = true;
listeners['document:pointerdown']({target:{closest: () => null}, pointerType:'touch'});
assert.equal(help.open, false);
console.log('Help interaction checks passed.');
