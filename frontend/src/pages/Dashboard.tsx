import { useEffect } from 'react';
import type { ReactNode } from 'react';
import { Activity, Database, Gauge, Radar, ShieldCheck, Timer } from 'lucide-react';
import { useStore } from '../store/useStore';

function MetricCard({ title, value, subtitle, icon }: { title: string; value: string; subtitle: string; icon: ReactNode }) {
  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
      <div className="flex items-center justify-between mb-3">
        <h3 className="text-xs uppercase tracking-widest text-slate-400">{title}</h3>
        <div className="text-slate-300">{icon}</div>
      </div>
      <div className="text-3xl font-bold text-white">{value}</div>
      <div className="text-xs text-slate-400 mt-2">{subtitle}</div>
    </div>
  );
}

export default function Dashboard() {
  const {
    activeCases,
    totalIdentified,
    sourcesProcessed,
    gpuLoad,
    fps,
    inferenceMs,
    chainLedgerEntries,
    inCount,
    outCount,
    connectSocket,
    fetchDashboard,
  } = useStore();

  useEffect(() => {
    connectSocket();
    fetchDashboard().catch((error) => {
      console.error('Failed to load dashboard', error);
    });
  }, [connectSocket, fetchDashboard]);

  return (
    <div className="space-y-6">
      <div className="flex items-end justify-between">
        <div>
          <h2 className="text-3xl font-bold text-white">Command Center</h2>
          <p className="text-sm text-slate-400 mt-1">Live metrics only. No synthetic values.</p>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
        <MetricCard title="Active Cases" value={String(activeCases)} subtitle="Derived from evidence vault case IDs" icon={<Database size={20} />} />
        <MetricCard title="Unique IDs" value={totalIdentified.toLocaleString()} subtitle="Tracked from current active video" icon={<Radar size={20} />} />
        <MetricCard title="Timeline Events" value={String(sourcesProcessed)} subtitle="Crossing and manual timeline events" icon={<Activity size={20} />} />
        <MetricCard title="Processing Load" value={`${gpuLoad.toFixed(1)}%`} subtitle="Estimated from live inference frame budget" icon={<Gauge size={20} />} />
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
        <MetricCard title="Inbound" value={String(inCount)} subtitle="Left to right crossings" icon={<ShieldCheck size={20} />} />
        <MetricCard title="Outbound" value={String(outCount)} subtitle="Right to left crossings" icon={<ShieldCheck size={20} />} />
        <MetricCard title="Stream FPS" value={fps.toFixed(2)} subtitle="Measured from tracker frame loop" icon={<Timer size={20} />} />
        <MetricCard title="Inference Time" value={`${inferenceMs.toFixed(2)} ms`} subtitle={`Ledger Entries: ${chainLedgerEntries}`} icon={<Gauge size={20} />} />
      </div>

      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
        <h3 className="text-base font-semibold text-white mb-2">System Notes</h3>
        <ul className="text-sm text-slate-300 space-y-2 list-disc list-inside">
          <li>Tracking metrics are generated from YOLO detections and line-crossing logic.</li>
          <li>Evidence metrics are generated from stored encrypted evidence metadata.</li>
          <li>Chain of custody count reflects immutable append-only ledger entries.</li>
        </ul>
      </div>
    </div>
  );
}
