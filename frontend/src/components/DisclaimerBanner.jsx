import React from 'react';
import {ShieldAlert} from 'lucide-react';

export default function DisclaimerBanner() {
  return <aside className="flex items-start gap-3 rounded-xl border border-amber-200/80 bg-amber-50/85 px-4 py-3 text-sm leading-relaxed text-amber-950 shadow-sm">
    <ShieldAlert size={19} className="mt-0.5 shrink-0" aria-hidden="true"/>
    <p className="font-semibold">For academic and research purposes only — not intended for standalone clinical diagnosis.</p>
  </aside>;
}
