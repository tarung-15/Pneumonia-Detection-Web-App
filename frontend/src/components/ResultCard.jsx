import React, {useState} from 'react';
import {CircleAlert, CircleCheck, Clock3, Layers, Printer} from 'lucide-react';

function ScoreBar({label, score, color}) {
  return <div className="min-w-0">
    <div className="mb-2 flex items-center justify-between gap-2 text-sm">
      <span className="font-medium text-slate-700">{label}</span>
      <span className="font-semibold tabular-nums text-slate-900">{score.toFixed(2)}%</span>
    </div>
    <div role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={100}
      aria-valuenow={Number(score.toFixed(2))} className="h-2 overflow-hidden rounded-full bg-slate-200">
      <div className={'h-full rounded-full ' + color} style={{width: score + '%'}}/>
    </div>
  </div>;
}

export default function ResultCard({result, preview}) {
  const [opacity, setOpacity] = useState(100);
  const flagged = result.prediction === 'Pneumonia';
  const Status = flagged ? CircleAlert : CircleCheck;
  const tone = flagged ? 'border-rose-200 bg-rose-50 text-rose-950' : 'border-emerald-200 bg-emerald-50 text-emerald-950';
  const bar = flagged ? 'bg-rose-600' : 'bg-emerald-600';
  const normal = flagged ? 100 - result.confidence : result.confidence;
  const pneumonia = 100 - normal;

  return <section className="assessment min-w-0 rounded-2xl border border-slate-200/80 bg-white p-4 shadow-sm sm:p-6" aria-labelledby="result-heading">
    <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
      <h2 id="result-heading" className="text-xl font-semibold tracking-tight text-slate-950">Model assessment</h2>
      <span className="inline-flex items-center gap-1.5 rounded-full bg-slate-100 px-2.5 py-1 text-sm font-medium tabular-nums text-slate-700"><Clock3 size={14} aria-hidden="true"/>{result.inference_ms} ms</span>
    </div>
    <div className={'mb-5 flex items-center gap-3 rounded-xl border px-4 py-4 text-lg font-semibold ' + tone}>
      <Status aria-hidden="true" size={24}/> {flagged ? 'Pneumonia Detected' : 'Normal'}
    </div>
    <ScoreBar label="Model confidence" score={result.confidence} color={bar}/>
    <div className="mt-5 rounded-xl border border-slate-200/80 bg-slate-50 p-3.5">
      <h3 className="mb-3 text-sm font-semibold text-slate-950">Class probabilities</h3>
      <div className="grid gap-4 sm:grid-cols-2">
        <ScoreBar label="Normal" score={normal} color="bg-emerald-600"/>
        <ScoreBar label="Pneumonia" score={pneumonia} color="bg-rose-600"/>
      </div>
      <p className="mt-3 text-sm text-slate-600">These model scores have no clinical calibration.</p>
    </div>
    <div className="assessment-frames mt-5 grid gap-3 sm:grid-cols-2">
      <figure>
        <figcaption className="mb-2 text-sm font-semibold text-slate-800">Original X-ray</figcaption>
        <div className="overflow-hidden rounded-xl bg-slate-950">
          <img className="aspect-square w-full object-contain" src={preview} alt="Original X-ray"/>
        </div>
      </figure>
      <figure>
        <figcaption className="mb-2 text-sm font-semibold text-slate-800">Grad-CAM overlay</figcaption>
        <div className="relative overflow-hidden rounded-xl bg-slate-950">
          <img className="aspect-square w-full object-contain" src={preview} alt=""/>
          <img className="heatmap-layer absolute inset-0 size-full object-contain" style={{opacity: opacity / 100}}
            src={'data:image/png;base64,' + result.gradcam_image} alt="Grad-CAM overlay for the predicted class"/>
        </div>
      </figure>
    </div>
    <div className="print-hidden mt-3 flex flex-wrap items-center gap-x-3 gap-y-2 rounded-lg bg-slate-50 px-3 py-2.5 text-sm text-slate-700">
      <Layers size={16} aria-hidden="true"/>
      <label htmlFor="heatmap-opacity" className="font-medium">Heatmap opacity</label>
      <input className="min-w-24 flex-1 accent-teal-700" id="heatmap-opacity" type="range"
        min="0" max="100" value={opacity} onChange={event => setOpacity(Number(event.target.value))}/>
      <output className="w-10 text-right tabular-nums" htmlFor="heatmap-opacity">{opacity}%</output>
    </div>
    <p className="mt-3 text-sm leading-relaxed text-slate-600">Grad-CAM highlights areas that influenced the predicted class. Use this assessment for research only.</p>
    <button type="button" onClick={() => window.print()}
      className="print-hidden mt-4 inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-semibold text-slate-800 hover:bg-slate-50">
      <Printer size={16} aria-hidden="true"/> Print / Save Research Summary
    </button>
  </section>;
}
