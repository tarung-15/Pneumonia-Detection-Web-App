// Run after launching the trained local stack. Uses Chromium's local automation API.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {existsSync, mkdtempSync, readFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join, resolve} from 'node:path';
import {setTimeout as sleep} from 'node:timers/promises';

const profile = mkdtempSync(join(tmpdir(), 'pneumoai-browser-'));
const browser = process.env.BROWSER_BINARY || 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const proc = spawn(browser, ['--headless=new','--disable-gpu','--no-first-run',
  '--remote-debugging-port=0','--user-data-dir='+profile,'about:blank'], {windowsHide:true});
let socket;
try {
  const ready = join(profile,'DevToolsActivePort');
  for (let i=0;i<300 && !existsSync(ready);i++) await sleep(100);
  const port = readFileSync(ready,'utf8').split(/\r?\n/)[0];
  const tabs = await (await fetch('http://127.0.0.1:'+port+'/json/list')).json();
  socket = new WebSocket(tabs.find(tab=>tab.type==='page').webSocketDebuggerUrl);
  await new Promise((ok, fail)=>{socket.onopen=ok; socket.onerror=fail;});
  const awaiting = new Map();
  let id = 0;
  socket.onmessage = ({data}) => {
    const message = JSON.parse(data);
    const waiter = awaiting.get(message.id);
    if (!waiter) return;
    awaiting.delete(message.id);
    if (message.error) waiter.reject(Error(message.error.message));
    else waiter.resolve(message.result);
  };
  function command(method, params={}) {
    const sequence = ++id;
    return new Promise((resolve,reject)=>{
      awaiting.set(sequence,{resolve,reject});
      socket.send(JSON.stringify({id:sequence,method,params}));
    });
  }
  async function ev(expression) {
    const reply = await command('Runtime.evaluate',{expression,returnByValue:true});
    if (reply.exceptionDetails) throw Error(reply.exceptionDetails.text);
    return reply.result.value;
  }
  async function until(expression) {
    for (let i=0;i<600;i++) {
      if (await ev(expression)) return;
      await sleep(200);
    }
    throw Error('Browser did not reach the expected state: '+expression);
  }
  await command('Page.navigate',{url:'http://127.0.0.1:5173/'});
  await until("Boolean(document.querySelector('#radiograph'))");
  await command('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:true});
  const {root} = await command('DOM.getDocument');
  const {nodeId} = await command('DOM.querySelector',{nodeId:root.nodeId,selector:'#radiograph'});
  await command('DOM.setFileInputFiles',{nodeId,files:[resolve('ml_pipeline/data/demo.png')]});
  await until("Boolean(document.querySelector('form button[type=submit]:enabled'))");
  await ev("document.querySelector('form button[type=submit]').click()");
  await until("Boolean(document.querySelector('#result-heading') || document.querySelector('[role=alert]'))");
  const error = await ev("document.querySelector('[role=alert]')?.textContent || ''");
  assert.equal(error,'');
  await until("document.querySelectorAll('figure img').length===3 && [...document.querySelectorAll('figure img')].every(im=>im.complete&&im.naturalWidth)");
  assert.ok(await ev('document.documentElement.scrollWidth <= innerWidth'));
  await ev("document.querySelector('#heatmap-opacity').focus()");
  await command('Input.dispatchKeyEvent', {type:'keyDown', key:'Home', code:'Home', windowsVirtualKeyCode:36});
  await command('Input.dispatchKeyEvent', {type:'keyUp', key:'Home', code:'Home', windowsVirtualKeyCode:36});
  await until("document.querySelector('.heatmap-layer').style.opacity === '0'");
  await ev("window.print = () => {window.summaryPrinted = true;}; document.querySelector('.assessment button').click()");
  assert.ok(await ev("window.summaryPrinted === true"));
  await command('Emulation.setEmulatedMedia', {media:'print'});
  assert.ok(await ev("getComputedStyle(document.querySelector('form')).display === 'none'"));
  await command('Emulation.setEmulatedMedia', {media:''});
  await ev("[...document.querySelectorAll('form button')].find(b=>b.textContent.trim()==='Normal').click()");
  await until("document.querySelector('form').textContent.includes('normal-research-sample.png')");
  await ev("document.querySelector('form button[type=submit]').click()");
  await until("document.querySelectorAll('.assessment figure img').length === 3");
  const metricsButton = "[...document.querySelectorAll('button')].find(b=>b.textContent.trim()==='Model Metrics')";
  await ev(metricsButton + ".focus()");
  await ev(metricsButton + ".click()");
  await until("Boolean(document.querySelector('dialog[open] polyline'))");
  assert.ok(await ev("document.querySelector('dialog').textContent.includes('1,166 images')"));
  await ev("document.querySelector('#metrics-tab-0').focus()");
  await command('Input.dispatchKeyEvent', {type:'keyDown', key:'ArrowRight', code:'ArrowRight', windowsVirtualKeyCode:39});
  await until("document.querySelector('#metrics-tab-1').getAttribute('aria-selected') === 'true'");
  await command('Input.dispatchKeyEvent', {type:'keyDown', key:'Escape', code:'Escape', windowsVirtualKeyCode:27});
  await until("!document.querySelector('dialog[open]')");
  assert.ok(await ev("document.activeElement === " + metricsButton));
  await ev(metricsButton + ".click()");
  await until("Boolean(document.querySelector('dialog[open]'))");
  await command('Input.dispatchMouseEvent', {type:'mousePressed', x:2, y:2, button:'left', clickCount:1});
  await command('Input.dispatchMouseEvent', {type:'mouseReleased', x:2, y:2, button:'left', clickCount:1});
  await until("!document.querySelector('dialog[open]')");
  await ev(metricsButton + ".click()");
  await until("Boolean(document.querySelector('dialog[open]'))");
  await ev("document.querySelector('[aria-label=\"Close model metrics\"]').click()");
  await until("!document.querySelector('dialog[open]')");
  console.log('Mobile upload, sample inference, slider, print view and metrics dialog passed.');
} finally {
  socket?.close();
  proc.kill();
}
