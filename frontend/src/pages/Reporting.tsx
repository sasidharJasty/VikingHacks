import { useEffect, useMemo, useState } from 'react';
import { Download, FileCheck2, FileLock2, ShieldCheck } from 'lucide-react';

const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000';

type EvidenceItem = {
  id: string;
  caseId: string;
  filename: string;
  contentType?: string;
  size: number;
  sha256: string;
  sha3_256: string;
  createdUtc: string;
  lastVerifiedUtc?: string | null;
};

type LedgerItem = {
  entry_id: string;
  timestampUtc: string;
  action: string;
  actor: string;
  evidence_id: string;
  entry_hash: string;
};

export default function Reporting() {
  const [evidence, setEvidence] = useState<EvidenceItem[]>([]);
  const [ledger, setLedger] = useState<LedgerItem[]>([]);
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [caseId, setCaseId] = useState('CASE-849');
  const [isLoading, setIsLoading] = useState(false);
  const [status, setStatus] = useState<string | null>(null);

  const ledgerCount = useMemo(() => ledger.length, [ledger]);

  const refresh = async () => {
    const [evRes, ledgerRes] = await Promise.all([
      fetch(`${API_BASE}/api/evidence`),
      fetch(`${API_BASE}/api/ledger?limit=200`),
    ]);

    if (!evRes.ok || !ledgerRes.ok) {
      throw new Error('Failed to load report data');
    }

    const evData = await evRes.json();
    const ledgerData = await ledgerRes.json();
    setEvidence(evData.items || []);
    setLedger(ledgerData.items || []);
  };

  useEffect(() => {
    refresh().catch((error) => {
      setStatus(error instanceof Error ? error.message : 'Failed to load evidence data');
    });
  }, []);

  const handleUpload = async () => {
    if (!uploadFile) {
      setStatus('Select a file before uploading');
      return;
    }

    try {
      setIsLoading(true);
      const form = new FormData();
      form.append('file', uploadFile);

      const response = await fetch(`${API_BASE}/api/evidence/ingest?case_id=${encodeURIComponent(caseId)}&actor=frontend-user`, {
        method: 'POST',
        body: form,
      });

      if (!response.ok) {
        const text = await response.text();
        throw new Error(`Upload failed: ${text}`);
      }

      setUploadFile(null);
      setStatus('Evidence encrypted, hashed, and logged in chain of custody');
      await refresh();
    } catch (error) {
      setStatus(error instanceof Error ? error.message : 'Upload failed');
    } finally {
      setIsLoading(false);
    }
  };

  const verifyEvidence = async (id: string) => {
    try {
      setIsLoading(true);
      const response = await fetch(`${API_BASE}/api/evidence/${id}/verify?actor=frontend-user`);
      if (!response.ok) {
        throw new Error('Verification failed');
      }
      const data = await response.json();
      setStatus(data.valid ? `Evidence ${id} hash verified successfully` : `Evidence ${id} integrity check failed`);
      await refresh();
    } catch (error) {
      setStatus(error instanceof Error ? error.message : 'Verification failed');
    } finally {
      setIsLoading(false);
    }
  };

  const exportReport = async () => {
    try {
      setIsLoading(true);
      const response = await fetch(`${API_BASE}/api/report/export?case_id=${encodeURIComponent(caseId)}&actor=frontend-user`, {
        method: 'POST',
      });
      if (!response.ok) {
        throw new Error('Export failed');
      }
      const data = await response.json();
      setStatus(`Report exported: ${data.path} | Verify: ${data.verifyUrl}`);
      await refresh();
    } catch (error) {
      setStatus(error instanceof Error ? error.message : 'Export failed');
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-2xl font-semibold text-white">Secure Evidence Vault and Report Builder</h2>
          <p className="text-sm text-slate-400">AES-256 encrypted storage, SHA-256 and SHA3-256 fingerprints, immutable chain of custody.</p>
        </div>
        <button
          onClick={exportReport}
          disabled={isLoading}
          className="bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white px-4 py-2 rounded-lg flex items-center gap-2 font-medium"
        >
          <Download size={18} /> Export Court Report
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="bg-slate-900 border border-slate-800 rounded-lg p-4">
          <h3 className="text-slate-100 font-semibold mb-3 flex items-center gap-2">
            <FileLock2 size={16} className="text-blue-400" /> Ingest Evidence
          </h3>
          <div className="space-y-3">
            <input
              value={caseId}
              onChange={(e) => setCaseId(e.target.value)}
              className="w-full bg-slate-800 border border-slate-700 rounded px-3 py-2 text-sm text-white"
              placeholder="Case ID"
            />
            <input
              type="file"
              onChange={(e) => setUploadFile(e.target.files?.[0] || null)}
              className="w-full text-sm text-slate-300"
            />
            <button
              onClick={handleUpload}
              disabled={isLoading}
              className="w-full bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white px-3 py-2 rounded"
            >
              Encrypt and Ingest
            </button>
          </div>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-lg p-4">
          <h3 className="text-slate-100 font-semibold mb-3 flex items-center gap-2">
            <ShieldCheck size={16} className="text-emerald-400" /> Integrity Summary
          </h3>
          <div className="space-y-2 text-sm">
            <div className="text-slate-300">Evidence Files: <span className="text-white font-semibold">{evidence.length}</span></div>
            <div className="text-slate-300">Ledger Entries: <span className="text-white font-semibold">{ledgerCount}</span></div>
            <div className="text-slate-300">Algorithms: <span className="text-white font-semibold">SHA-256, SHA3-256, AES-256-GCM</span></div>
            <div className="text-slate-300">Transport: <span className="text-white font-semibold">TLS ready via reverse proxy</span></div>
          </div>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-lg p-4">
          <h3 className="text-slate-100 font-semibold mb-3 flex items-center gap-2">
            <FileCheck2 size={16} className="text-orange-400" /> Status
          </h3>
          <p className="text-sm text-slate-300 min-h-[84px]">{status || 'No actions yet. Upload and verify evidence to populate the ledger.'}</p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="bg-slate-900 border border-slate-800 rounded-lg p-4 max-h-[420px] overflow-auto">
          <h3 className="text-slate-100 font-semibold mb-3">Evidence Vault</h3>
          <div className="space-y-2">
            {evidence.length === 0 && <p className="text-sm text-slate-400">No evidence ingested yet.</p>}
            {evidence.map((item) => (
              <div key={item.id} className="border border-slate-700 bg-slate-800 rounded p-3">
                <div className="text-sm text-slate-200 font-medium">{item.filename}</div>
                <div className="text-xs text-slate-400">Case: {item.caseId} | Size: {item.size} bytes</div>
                <div className="text-xs text-slate-500 mt-1 break-all">SHA-256: {item.sha256}</div>
                <div className="text-xs text-slate-500 break-all">SHA3-256: {item.sha3_256}</div>
                <div className="mt-2 flex gap-2">
                  <button
                    onClick={() => verifyEvidence(item.id)}
                    className="bg-blue-600 hover:bg-blue-500 text-white px-2 py-1 rounded text-xs"
                    disabled={isLoading}
                  >
                    Verify
                  </button>
                  <a
                    href={`${API_BASE}/api/evidence/${item.id}/download?actor=frontend-user`}
                    className="bg-slate-700 hover:bg-slate-600 text-slate-100 px-2 py-1 rounded text-xs"
                  >
                    Download
                  </a>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-lg p-4 max-h-[420px] overflow-auto">
          <h3 className="text-slate-100 font-semibold mb-3">Chain of Custody Ledger</h3>
          <div className="space-y-2">
            {ledger.length === 0 && <p className="text-sm text-slate-400">No ledger entries yet.</p>}
            {ledger.slice().reverse().map((entry) => (
              <div key={entry.entry_id} className="border border-slate-700 bg-slate-800 rounded p-2">
                <div className="text-xs text-slate-200">{entry.action} | {entry.actor}</div>
                <div className="text-[11px] text-slate-500">{new Date(entry.timestampUtc).toLocaleString()}</div>
                <div className="text-[11px] text-slate-500 break-all">Hash: {entry.entry_hash}</div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
