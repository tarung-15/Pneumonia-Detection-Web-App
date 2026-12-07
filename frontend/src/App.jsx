import React, {useEffect, useState} from 'react';
import {Activity, BarChart2, Cpu, FileImage, LoaderCircle, ScanLine} from 'lucide-react';
import DisclaimerBanner from './components/DisclaimerBanner';
import UploadZone from './components/UploadZone';
import ResultCard from './components/ResultCard';
import ModelMetricsModal from './components/ModelMetricsModal';

const samples = [
  {label: 'Normal', path: '/demo-samples/normal.png', filename: 'normal-research-sample.png'},
  {label: 'Pneumonia', path: '/demo-samples/pneumonia.png', filename: 'pneumonia-research-sample.png'}
];

export default function App() {
  const [metricsOpen, setMetricsOpen] = useState(false);
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState('');
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [loadingSample, setLoadingSample] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const locked = busy || Boolean(loadingSample);

  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/health/', {signal: controller.signal})
      .then(response => response.json())
      .then(data => setNotice(data.ready ? '' : data.detail))
      .catch(error => {
        if (error.name !== 'AbortError') setNotice('The local inference service is unavailable.');
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!file) {setPreview(''); return;}
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function choose(item) {
    if (!item) return;
    setResult(null);
    setError('');
    if (!['image/png', 'image/jpeg'].includes(item.type) || item.size > 10 * 1024**2 || !item.size) {
      setFile(null);
      setError('Choose a PNG or JPEG image of at most 10 MiB.');
      return;
    }
    setFile(item);
  }

  async function chooseSample(sample) {
    setLoadingSample(sample.label);
    setError('');
    try {
      const response = await fetch(sample.path, {signal: AbortSignal.timeout(10000)});
      if (!response.ok || response.headers.get('content-type') !== 'image/png') throw new Error();
      const image = await response.blob();
      choose(new File([image], sample.filename, {type: 'image/png'}));
    } catch {
      setError('This local sample is unavailable. Choose an X-ray file to continue.');
    } finally {
      setLoadingSample('');
    }
  }

  async function submit(event) {
    event.preventDefault();
    if (!file || locked) return;
    setResult(null);
    setError('');
    setBusy(true);
    const body = new FormData();
    body.append('image', file);
    try {
      const response = await fetch('/api/predict/', {
        method: 'POST', body, signal: AbortSignal.timeout(120000)
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || 'Prediction failed.');
      setResult(payload);
      setNotice('');
    } catch (exception) {
      setError(exception instanceof SyntaxError
        ? 'The local service returned an unreadable response.'
        : exception.message);
    } finally {
      setBusy(false);
    }
  }

  return <>
    <header className="workstation-header border-b border-slate-700 bg-[#0c2334] px-5 py-4 text-white">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 text-xl font-semibold tracking-tight">
          <span className="grid size-9 place-items-center rounded-lg bg-teal-500/20 text-teal-200"><Activity size={21} aria-hidden="true"/></span>
          PneumoAI
        </div>
        <span className="inline-flex items-center gap-2 rounded-full border border-teal-300/25 bg-teal-400/10 px-3 py-1.5 text-sm font-medium text-teal-100 print:text-slate-900">
          <Cpu size={16} aria-hidden="true"/> DenseNet121
        </span>
      </div>
    </header>
    <main className="workstation-main mx-auto max-w-7xl space-y-5 px-4 py-7 sm:px-6 sm:py-9">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h1 className="text-3xl font-semibold tracking-tight text-slate-950 sm:text-4xl">Chest X-ray research workspace</h1>
        <button type="button" aria-haspopup="dialog" onClick={() => setMetricsOpen(true)}
          className="print-hidden inline-flex items-center gap-2 rounded-xl border border-teal-200 bg-white px-4 py-2.5 text-sm font-semibold text-teal-900 shadow-sm transition hover:bg-teal-50">
          <BarChart2 size={18} aria-hidden="true"/> Model Metrics
        </button>
      </div>
      <DisclaimerBanner/>
      {notice && <p className="print-hidden rounded-xl border border-slate-200 bg-white p-4" role="status">{notice}</p>}
      <div className="workspace-grid grid items-start gap-5 lg:grid-cols-[minmax(300px,4fr)_minmax(0,7fr)]">
        <form onSubmit={submit} className="print-hidden min-w-0 space-y-4 rounded-2xl border border-slate-200/80 bg-white p-4 shadow-sm sm:p-6">
          <h2 className="text-xl font-semibold tracking-tight text-slate-950">Upload a chest X-ray</h2>
          <UploadZone file={file} preview={preview} busy={locked} onFile={choose}/>
          <div className="rounded-xl border border-slate-200/80 bg-slate-50 p-3">
            <p className="mb-2 text-sm font-semibold text-slate-800">Try a sample X-ray</p>
            <div className="flex flex-wrap gap-2">
              {samples.map(sample => <button key={sample.label} type="button" disabled={locked}
                onClick={() => chooseSample(sample)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-800 transition hover:border-teal-700 hover:text-teal-800 disabled:opacity-55">
                {loadingSample === sample.label
                  ? <LoaderCircle size={15} className="animate-spin" aria-hidden="true"/>
                  : <FileImage size={15} aria-hidden="true"/>}
                {sample.label}
              </button>)}
            </div>
          </div>
          <button type="submit" disabled={!file || locked}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-teal-800 to-cyan-800 px-5 py-3 font-semibold text-white shadow-sm transition hover:-translate-y-0.5 hover:shadow-md disabled:translate-y-0 disabled:opacity-50 disabled:shadow-none motion-reduce:transform-none">
            {busy ? <LoaderCircle size={19} className="animate-spin" aria-hidden="true"/> : <ScanLine size={19} aria-hidden="true"/>}
            {busy ? 'Analyzing X-ray…' : 'Analyze X-ray'}
          </button>
          {error && <p role="alert" className="rounded-lg bg-rose-50 px-3 py-2 text-sm text-rose-900">{error}</p>}
        </form>
        {result ? <ResultCard result={result} preview={preview}/> :
          <section className="print-hidden rounded-2xl border border-slate-200/80 bg-white p-4 shadow-sm sm:p-6" aria-labelledby="result-heading">
            <h2 id="result-heading" className="text-xl font-semibold tracking-tight text-slate-950">Model assessment</h2>
            <div className="mt-4 grid min-h-72 place-items-center rounded-xl border border-slate-700 bg-slate-950 p-5 text-center text-slate-200">
              <div>
                {busy ? <LoaderCircle size={32} className="mx-auto mb-4 animate-spin text-teal-300" aria-hidden="true"/>
                  : <ScanLine size={32} className="mx-auto mb-4 text-teal-300" aria-hidden="true"/>}
                <p role="status">{busy ? 'Generating the prediction and Grad-CAM overlay…' : 'Choose a chest X-ray or a sample, then select Analyze X-ray.'}</p>
              </div>
            </div>
          </section>}
      </div>
    </main>
    {metricsOpen && <ModelMetricsModal onClose={() => setMetricsOpen(false)}/>}
  </>;
}
