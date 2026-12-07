import React, {useRef, useState} from 'react';
import {FileImage, Replace, Upload} from 'lucide-react';

export default function UploadZone({file, preview, busy, onFile}) {
  const input = useRef(null);
  const [dragging, setDragging] = useState(false);
  return <div className={dragging ? 'rounded-xl ring-2 ring-teal-500' : ''}
    onDragOver={event => {event.preventDefault(); if (!busy) setDragging(true);}}
    onDragLeave={event => {
      if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false);
    }}
    onDrop={event => {
      event.preventDefault();
      setDragging(false);
      if (!busy) onFile(event.dataTransfer.files[0]);
    }}>
    <input ref={input} id="radiograph" type="file" accept="image/png,image/jpeg" hidden
      disabled={busy} aria-label="Choose a chest X-ray"
      onChange={event => {onFile(event.target.files[0]); event.target.value = '';}}/>
    {preview ? <div className="relative overflow-hidden rounded-xl bg-slate-950">
      <img src={preview} alt="Selected X-ray preview" className="h-64 w-full object-contain sm:h-72"/>
      <button type="button" disabled={busy} onClick={() => input.current.click()}
        className="absolute right-3 top-3 inline-flex items-center gap-2 rounded-lg border border-white/20 bg-slate-900/90 px-3 py-2 text-sm font-medium text-white hover:bg-slate-700 disabled:opacity-50">
        <Replace size={15} aria-hidden="true"/> Replace Image
      </button>
      <div title={file?.name} className="absolute bottom-3 left-3 right-3 flex w-fit max-w-[calc(100%-1.5rem)] items-center gap-2 rounded-md bg-slate-900/90 px-2.5 py-1.5 text-sm text-slate-100">
        <FileImage size={15} className="shrink-0" aria-hidden="true"/><span className="truncate">{file?.name}</span>
      </div>
    </div> : <button type="button" disabled={busy} onClick={() => input.current.click()}
      className="flex min-h-64 w-full flex-col items-center justify-center gap-3 rounded-xl border border-dashed border-slate-300 bg-slate-50 px-4 py-8 text-center transition hover:border-teal-600 hover:bg-teal-50/60 disabled:opacity-60">
      <span className="grid size-12 place-items-center rounded-xl border border-teal-200 bg-teal-50 text-teal-800"><Upload size={22} aria-hidden="true"/></span>
      <span className="font-semibold text-slate-900">Drop an X-ray here or browse</span>
      <span className="text-sm text-slate-600">PNG or JPEG · Up to 10 MiB</span>
    </button>}
  </div>;
}
