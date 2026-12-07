import React, {useEffect, useRef, useState} from 'react';
import {Activity, Blocks, Focus, Image, Layers, X} from 'lucide-react';
import roc from '../model-roc.json';

// Update this snapshot and regenerate model-roc.json together after a verified evaluation.
const METRICS_DATA = {
  sourceImages: 5856,
  testImages: 1166,
  accuracy: 96.91,
  precision: 97.33,
  recall: 98.47,
  f1: 97.89,
  auc: 0.9933,
  counts: {tn: 293, fp: 23, fn: 13, tp: 837},
  loss: 'Weighted Cross-Entropy',
  optimizer: 'AdamW',
  input: '224 × 224 RGB',
  roc: roc.points
};

const TABS = ['Test Set Performance', 'Model Architecture & Pipeline'];
const AXIS_TICKS = [0, .25, .5, .75, 1];

function ConfusionMatrix() {
  const {tn, fp, fn, tp} = METRICS_DATA.counts;
  const cells = [
    [{label: 'True Normal', count: tn}, {label: 'False Pneumonia', count: fp, error: true}],
    [{label: 'False Normal', count: fn, error: true}, {label: 'True Pneumonia', count: tp}]
  ];
  const largest = Math.max(tn, fp, fn, tp);
  return <figure className="min-w-0 rounded-xl border border-slate-200 p-4">
    <figcaption className="mb-3 text-base font-semibold text-slate-950">Confusion matrix</figcaption>
    <table className="w-full table-fixed border-separate border-spacing-1.5 text-center text-sm">
      <thead><tr><th className="w-[27%] text-left text-xs font-medium text-slate-500">Actual ↓<br/>Predicted →</th>
        <th scope="col">Normal</th><th scope="col">Pneumonia</th></tr></thead>
      <tbody>{cells.map((row, index) => <tr key={index}>
        <th scope="row" className="break-words text-left font-medium">{index === 0 ? 'Normal' : 'Pneumonia'}</th>
        {row.map(cell => <td key={cell.label} className="rounded-lg p-2"
          style={{backgroundColor: cell.error
            ? 'rgba(244,63,94,.10)' : `rgba(16,185,129,${.12 + .26 * cell.count / largest})`}}
          title={`${cell.label}: ${cell.count} held-out images`}>
          <strong className="block text-lg tabular-nums">{cell.count}</strong>
          <span className="block text-xs leading-tight text-slate-700">{cell.label}</span>
        </td>)}
      </tr>)}</tbody>
    </table>
    <p className="mt-2 text-sm text-slate-600">At the app’s 0.50 decision threshold.</p>
  </figure>;
}

function RocCurve() {
  const x = n => 60 + n * 240;
  const y = n => 180 - n * 146;
  const points = METRICS_DATA.roc.map(([fpr, tpr]) => `${x(fpr)},${y(tpr)}`).join(' ');
  return <figure className="min-w-0 rounded-xl border border-slate-200 p-4">
    <figcaption className="flex flex-wrap items-center justify-between gap-2 font-semibold text-slate-950">
      ROC curve <span className="rounded-full bg-teal-50 px-2.5 py-1 text-xs text-teal-900">AUC = {METRICS_DATA.auc.toFixed(4)}</span>
    </figcaption>
    <svg viewBox="0 0 320 218" role="img" aria-labelledby="roc-title roc-description" className="mx-auto mt-1 w-full max-w-sm">
      <title id="roc-title">DenseNet121 receiver operating characteristic</title>
      <desc id="roc-description">True positive rate against false positive rate on held-out images. The dashed diagonal represents random ranking.</desc>
      {AXIS_TICKS.map(tick => <g key={tick} fontSize="10" fill="#475569">
        <path d={`M ${x(0)} ${y(tick)} H ${x(1)} M ${x(tick)} ${y(0)} V ${y(1)}`} stroke="#e2e8f0"/>
        <text x="53" y={y(tick)+3} textAnchor="end">{tick}</text>
        <text x={x(tick)} y="195" textAnchor="middle">{tick}</text>
      </g>)}
      <path d={`M ${x(0)} ${y(0)} L ${x(1)} ${y(1)}`} stroke="#64748b" strokeDasharray="5 4" fill="none"/>
      <path d={`M ${x(0)} ${y(1)} V ${y(0)} H ${x(1)}`} stroke="#475569" fill="none"/>
      <polyline points={points} stroke="#0f766e" strokeWidth="2.5" strokeLinejoin="round" fill="none"/>
      <text x="180" y="212" fontSize="12" textAnchor="middle" fill="#334155">False positive rate</text>
      <text x="16" y="107" fontSize="12" textAnchor="middle" fill="#334155" transform="rotate(-90 16 107)">True positive rate</text>
    </svg>
  </figure>;
}

function Performance() {
  const metrics = [
    ['Accuracy', 'accuracy'], ['Precision', 'precision'], ['Recall (sensitivity)', 'recall'], ['F1-score', 'f1']
  ];
  const details = [
    ['Test split', `${METRICS_DATA.testImages.toLocaleString()} images`],
    ['Loss function', METRICS_DATA.loss], ['Optimizer', METRICS_DATA.optimizer], ['Input resolution', METRICS_DATA.input]
  ];
  return <>
    <dl className="grid grid-cols-2 gap-3 lg:grid-cols-4">{metrics.map(([label, key]) =>
      <div key={key} className={'rounded-xl border p-3.5 ' + (key === 'recall' ? 'border-teal-200 bg-teal-50' : 'border-slate-200 bg-slate-50')}>
        <dt className="text-sm font-medium text-slate-700">{label}</dt>
        <dd className="mt-1 text-2xl font-semibold tabular-nums text-slate-950">{METRICS_DATA[key].toFixed(2)}%</dd>
        {key === 'recall' && <p className="mt-1 text-xs text-teal-900">Tracks missed positive cases</p>}
      </div>)}
    </dl>
    <div className="mt-4 grid gap-4 md:grid-cols-2"><ConfusionMatrix/><RocCurve/></div>
    <dl className="mt-4 grid grid-cols-2 gap-3 rounded-xl border border-slate-200 bg-slate-50 p-4 text-sm lg:grid-cols-4">
      {details.map(([term, value]) => <div key={term}><dt className="text-slate-600">{term}</dt><dd className="mt-1 font-semibold">{value}</dd></div>)}
    </dl>
    <p className="mt-3 text-sm text-slate-600">Held-out test split (~20% of the dataset), grouped by filename prefix to reduce the risk of data leakage.</p>
  </>;
}

const pipeline = [
  [Image, 'Input preprocessing', 'Grayscale → aspect-preserving 224 × 224 canvas → three channels → ImageNet normalization.'],
  [Blocks, 'DenseNet121 backbone', 'Four dense blocks with transition layers and about 7 million parameters in this model. Layers reuse earlier feature maps within each block.'],
  [Layers, 'Custom classification head', 'Global average pooling (1,024 features) → Dropout(0.3) → Linear(1,024, 2).'],
  [Focus, 'Explainability engine', 'Grad-CAM uses features.denseblock4 to highlight contributions to the predicted class.']
];

function Architecture() {
  return <>
    <ol className="grid gap-3 md:grid-cols-2">
      {pipeline.map(([Icon, title, description]) =>
        <li key={title} className="flex gap-3 rounded-xl border border-slate-200 bg-slate-50 p-4">
          <span className="grid size-9 shrink-0 place-items-center rounded-lg bg-teal-100 text-teal-800"><Icon size={18} aria-hidden="true"/></span>
          <div><h3 className="font-semibold text-slate-950">{title}</h3><p className="mt-1 text-sm leading-relaxed text-slate-700">{description}</p></div>
        </li>)}
    </ol>
    <aside className="mt-4 rounded-xl border border-teal-200 bg-teal-50 p-4 text-teal-950">
      <h3 className="flex items-center gap-2 font-semibold"><Activity size={17} aria-hidden="true"/> Why DenseNet121?</h3>
      <ul className="mt-2 list-disc space-y-1 pl-5 text-sm">
        <li>CheXNet provides a research precedent for DenseNet on chest radiographs.</li>
        <li>Feature reuse lets later layers draw on earlier edge and texture patterns that may matter for subtle opacities.</li>
        <li>The saved project checkpoint is about 28 MB.</li>
      </ul>
    </aside>
  </>;
}

export default function ModelMetricsModal({onClose}) {
  const dialog = useRef(null);
  const [tab, setTab] = useState(0);

  useEffect(() => {
    const node = dialog.current;
    const previousFocus = document.activeElement;
    node.showModal();
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    return () => {
      node.close();
      document.body.style.overflow = previousOverflow;
      previousFocus?.focus();
    };
  }, []);

  function moveTab(event) {
    const offsets = {ArrowLeft: -1, ArrowRight: 1};
    if (!(event.key in offsets) && !['Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? TABS.length - 1
      : (tab + offsets[event.key] + TABS.length) % TABS.length;
    setTab(next);
    dialog.current.querySelector(`#metrics-tab-${next}`).focus();
  }

  return <dialog ref={dialog} aria-labelledby="metrics-title" aria-describedby="metrics-subtitle"
    className="print-hidden m-auto max-h-[calc(100dvh-2rem)] w-[min(58rem,calc(100%-2rem))] max-w-none overflow-auto rounded-2xl bg-white text-slate-900 shadow-2xl backdrop:bg-slate-900/60 backdrop:backdrop-blur-sm"
    onCancel={event => {event.preventDefault(); onClose();}}
    onClick={event => {
      if (event.target !== event.currentTarget) return;
      const bounds = event.currentTarget.getBoundingClientRect();
      if (event.clientX < bounds.left || event.clientX > bounds.right
          || event.clientY < bounds.top || event.clientY > bounds.bottom) onClose();
    }}>
    <header className="flex items-start justify-between gap-3 border-b border-slate-200 bg-slate-50 px-4 py-4 sm:px-6">
      <div><h2 id="metrics-title" className="text-xl font-semibold tracking-tight sm:text-2xl">DenseNet121 – Model Performance & Architecture</h2>
        <p id="metrics-subtitle" className="mt-1 text-sm text-slate-600">Kaggle Chest X-Ray Dataset • {METRICS_DATA.sourceImages.toLocaleString()} Radiographs</p></div>
      <button type="button" autoFocus onClick={onClose} aria-label="Close model metrics"
        className="grid size-9 shrink-0 place-items-center rounded-lg text-slate-700 hover:bg-slate-200"><X size={20} aria-hidden="true"/></button>
    </header>
    <div className="px-4 py-4 sm:px-6">
      <div role="tablist" aria-label="Model information" onKeyDown={moveTab} className="mb-4 flex gap-1 rounded-xl bg-slate-100 p-1">
        {TABS.map((label, index) => <button key={label} id={`metrics-tab-${index}`} type="button" role="tab"
          aria-selected={tab === index} aria-controls={`metrics-panel-${index}`} tabIndex={tab === index ? 0 : -1}
          onClick={() => setTab(index)}
          className={'flex-1 rounded-lg px-2 py-2 text-sm font-semibold ' + (tab === index ? 'bg-white text-teal-900 shadow-sm' : 'text-slate-600 hover:text-slate-900')}>
          {label}
        </button>)}
      </div>
      {TABS.map((label, index) => <div key={label} role="tabpanel" id={`metrics-panel-${index}`}
        aria-labelledby={`metrics-tab-${index}`} hidden={tab !== index} tabIndex={0}>
        {tab === index && (index === 0 ? <Performance/> : <Architecture/>)}
      </div>)}
    </div>
  </dialog>;
}
