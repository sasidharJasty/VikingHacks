import { useEffect, useMemo, useRef, useState } from 'react';
import { BarChart3, Search, Upload, Users, Video, Gauge } from 'lucide-react';
import { useStore } from '../store/useStore';

const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000';

type TimelineEvent = {
  id: string;
  type: string;
  timestampUtc: string;
  direction?: string;
  trackId?: number;
  videoSec?: number;
  frameIndex?: number;
  confidence?: number;
};

type PersonCard = {
  id: number;
  confidence: number;
  thumbnailBase64?: string;
  lastSeenUtc?: string;
};

type ReIdMatch = {
  id: number;
  matchConfidence: number;
  thumbnailBase64?: string;
  lastSeenUtc?: string;
};

type HeatPoint = [number, number, number];

type VideoEntry = {
  name: string;
  path: string;
  size: number;
  updatedUtc: string;
};

export default function Investigation() {
  const { inCount, outCount } = useStore();
  const rawVideoRef = useRef<HTMLVideoElement | null>(null);
  const analyzedVideoRef = useRef<HTMLVideoElement | null>(null);
  const [activeTab, setActiveTab] = useState<'playback' | 'timeline' | 'sources' | 'gallery' | 'reid'>('playback');

  const [confidenceThreshold, setConfidenceThreshold] = useState(0.25);
  const [seekPercent, setSeekPercent] = useState(0);
  const [appliedSeekSec, setAppliedSeekSec] = useState(0);
  const [videoDurationSec, setVideoDurationSec] = useState(0);
  const [sourceFps, setSourceFps] = useState(0);
  const [timelineEvents, setTimelineEvents] = useState<TimelineEvent[]>([]);
  const [gallery, setGallery] = useState<PersonCard[]>([]);
  const [matches, setMatches] = useState<ReIdMatch[]>([]);
  const [selectedPerson, setSelectedPerson] = useState<number | null>(null);
  const [heatmapPoints, setHeatmapPoints] = useState<HeatPoint[]>([]);
  const [activeVideo, setActiveVideo] = useState('');
  const [videos, setVideos] = useState<VideoEntry[]>([]);
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [streamNonce, setStreamNonce] = useState(0);
  const [playerMode, setPlayerMode] = useState<'raw' | 'analyzed'>('raw');
  const [hasPreprocessed, setHasPreprocessed] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [isBusy, setIsBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const rawVideoUrl = useMemo(() => {
    const active = encodeURIComponent(activeVideo || '');
    return `${API_BASE}/api/video/file?video=${active}&n=${streamNonce}`;
  }, [activeVideo, streamNonce]);

  const analyzedVideoUrl = useMemo(() => {
    const active = encodeURIComponent(activeVideo || '');
    const conf = encodeURIComponent(confidenceThreshold.toFixed(2));
    return `${API_BASE}/api/video/preprocessed/file?video=${active}&min_confidence=${conf}&n=${streamNonce}`;
  }, [activeVideo, confidenceThreshold, streamNonce]);

  const refreshCore = async () => {
    const videoRes = await fetch(`${API_BASE}/api/video/status?min_confidence=${confidenceThreshold.toFixed(2)}`);
    if (!videoRes.ok) {
      throw new Error('Video status endpoint failed');
    }
    const videoData = await videoRes.json();

    setActiveVideo(videoData.activeVideoName || '');
    setVideos(videoData.videos || []);
    if (videoData.meta) {
      setVideoDurationSec(Number(videoData.meta.durationSec || 0));
      setSourceFps(Number(videoData.meta.sourceFps || 0));
      setHasPreprocessed(Boolean(videoData.meta.preprocessedVideoPath));
    }

    const [timelineRes, heatmapRes] = await Promise.all([
      fetch(`${API_BASE}/api/timeline/events`),
      fetch(`${API_BASE}/api/heatmap`),
    ]);
    if (!timelineRes.ok || !heatmapRes.ok) {
      throw new Error('Timeline or heatmap endpoint failed');
    }
    const timelineData = await timelineRes.json();
    const heatmapData = await heatmapRes.json();
    setTimelineEvents((timelineData.items || []).slice(0, 120));
    setHeatmapPoints(heatmapData.points || []);

    setError(null);
  };

  const refreshGallery = async () => {
    const galleryRes = await fetch(`${API_BASE}/api/person-gallery?limit=24&include_thumbnails=true`);
    if (!galleryRes.ok) {
      throw new Error('Person gallery endpoint failed');
    }
    const galleryData = await galleryRes.json();
    setGallery(galleryData.items || []);
  };

  useEffect(() => {
    if (activeVideo) {
      setStreamNonce((prev) => prev + 1);
      setSeekPercent(0);
      setAppliedSeekSec(0);
    }
  }, [activeVideo, playerMode]);

  const applySeek = () => {
    if (videoDurationSec <= 0) {
      return;
    }
    const sec = (seekPercent / 100) * videoDurationSec;
    if (playerMode === 'raw' && rawVideoRef.current) {
      rawVideoRef.current.currentTime = sec;
    } else if (playerMode === 'analyzed' && analyzedVideoRef.current) {
      analyzedVideoRef.current.currentTime = sec;
    } else {
      setAppliedSeekSec(sec);
    }
  };

  const jumpToEvent = (event: TimelineEvent) => {
    const sec = Math.max(0, Number(event.videoSec || 0));
    setSeekPercent(videoDurationSec > 0 ? Math.min(100, (sec / videoDurationSec) * 100) : 0);

    if (playerMode === 'raw' && rawVideoRef.current) {
      rawVideoRef.current.currentTime = sec;
      return;
    }

    if (playerMode === 'analyzed' && analyzedVideoRef.current) {
      analyzedVideoRef.current.currentTime = sec;
      return;
    }

    setAppliedSeekSec(sec);
  };

  const entryExitEvents = useMemo(
    () => timelineEvents.filter((e) => e.type === 'frame_boundary' && (e.direction === 'in' || e.direction === 'out')),
    [timelineEvents],
  );

  const preprocessVideo = async () => {
    try {
      setIsBusy(true);
      setMessage('Preprocessing full video for smoother analyzed playback...');
      const response = await fetch(`${API_BASE}/api/video/preprocess?min_confidence=${confidenceThreshold.toFixed(2)}&actor=frontend-user`, {
        method: 'POST',
      });
      if (!response.ok) {
        throw new Error(await response.text());
      }
      await Promise.all([refreshCore(), refreshGallery()]);
      setPlayerMode('analyzed');
      setStreamNonce((prev) => prev + 1);
      setMessage('Preprocessing complete. Playback, timeline, and gallery are now prepopulated from the preprocessed pass.');
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Video preprocess failed');
    } finally {
      setIsBusy(false);
    }
  };

  useEffect(() => {
    let active = true;
    const needsGallery = activeTab === 'gallery' || activeTab === 'reid' || activeTab === 'timeline' || activeTab === 'playback';

    const load = async () => {
      try {
        await refreshCore();
        if (needsGallery) {
          await refreshGallery();
        }
      } catch (e) {
        if (!active) {
          return;
        }
        setError(e instanceof Error ? e.message : 'Failed to load investigation data');
      }
    };

    load();
    const coreInterval = window.setInterval(() => {
      void refreshCore().catch((e) => {
        if (active) {
          setError(e instanceof Error ? e.message : 'Failed to refresh stream data');
        }
      });
    }, 8000);
    let galleryInterval: number | undefined;
    if (needsGallery) {
      galleryInterval = window.setInterval(() => {
        void refreshGallery().catch((e) => {
          if (active) {
            setError(e instanceof Error ? e.message : 'Failed to refresh gallery');
          }
        });
      }, 10000);
    }

    return () => {
      active = false;
      window.clearInterval(coreInterval);
      if (galleryInterval !== undefined) {
        window.clearInterval(galleryInterval);
      }
    };
  }, [playerMode, activeTab]);

  const runReId = async (personId: number) => {
    try {
      setSelectedPerson(personId);
      const response = await fetch(`${API_BASE}/api/reid/search`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ queryPersonId: personId, topK: 8 }),
      });

      if (!response.ok) {
        throw new Error('ReID endpoint failed');
      }

      const data = await response.json();
      setMatches(data.matches || []);
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'ReID search failed');
    }
  };

  const uploadVideo = async () => {
    if (!uploadFile) {
      setError('Select a video file first');
      return;
    }

    if (!uploadFile.type.startsWith('video/')) {
      setError('Please choose a valid video file');
      return;
    }

    try {
      setIsBusy(true);
      const form = new FormData();
      form.append('file', uploadFile);
      form.append('actor', 'frontend-user');

      const response = await fetch(`${API_BASE}/api/video/upload`, {
        method: 'POST',
        body: form,
      });

      if (!response.ok) {
        throw new Error(await response.text());
      }

      const payload = await response.json();
      setUploadFile(null);
      setMessage(`Uploaded and activated: ${payload.activeVideoName}`);
      if (playerMode === 'analyzed') {
        await Promise.all([refreshCore(), refreshGallery()]);
      } else {
        await refreshCore();
      }
      setStreamNonce((prev) => prev + 1);
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Video upload failed');
    } finally {
      setIsBusy(false);
    }
  };

  const selectVideo = async (filename: string) => {
    try {
      setIsBusy(true);
      const response = await fetch(`${API_BASE}/api/video/select?actor=frontend-user`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ filename }),
      });
      if (!response.ok) {
        throw new Error(await response.text());
      }
      const payload = await response.json();
      setMessage(`Switched active video to: ${payload.activeVideoName}`);
      await refreshCore();
      setStreamNonce((prev) => prev + 1);
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Video select failed');
    } finally {
      setIsBusy(false);
    }
  };

  return (
    <div className="h-[calc(100vh-140px)] flex flex-col gap-4">
      <header className="rounded-2xl border border-slate-800 bg-[radial-gradient(ellipse_at_top_left,_rgba(8,47,73,0.5),_rgba(15,23,42,0.95)_55%)] p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-white text-2xl font-semibold tracking-tight">Investigation Workspace</h2>
            <p className="text-sm text-slate-300">Large, task-focused tabs for playback, timeline, source control, and identity search.</p>
          </div>
          <div className="flex flex-wrap gap-2 text-xs">
            <span className="px-2.5 py-1.5 rounded-full border border-emerald-600/50 bg-emerald-500/10 text-emerald-300">IN {inCount}</span>
            <span className="px-2.5 py-1.5 rounded-full border border-rose-600/50 bg-rose-500/10 text-rose-300">OUT {outCount}</span>
            <span className="px-2.5 py-1.5 rounded-full border border-slate-600 bg-slate-900 text-slate-300">Active: {activeVideo || 'none'}</span>
          </div>
        </div>
      </header>

      <nav className="rounded-xl border border-slate-800 bg-slate-900 p-2 grid grid-cols-2 md:grid-cols-5 gap-2">
        {[
          { key: 'playback', label: 'Playback', icon: Video },
          { key: 'timeline', label: 'Timeline', icon: BarChart3 },
          { key: 'sources', label: 'Sources', icon: Upload },
          { key: 'gallery', label: 'Gallery', icon: Users },
          { key: 'reid', label: 'ReID', icon: Search },
        ].map((tab) => {
          const Icon = tab.icon;
          const isActive = activeTab === tab.key;
          return (
            <button
              key={tab.key}
              onClick={() => setActiveTab(tab.key as typeof activeTab)}
              className={`flex items-center justify-center gap-2 rounded-lg px-3 py-2 text-sm font-medium transition ${isActive ? 'bg-cyan-400 text-slate-950' : 'bg-slate-800 text-slate-200 hover:bg-slate-700'}`}
            >
              <Icon size={15} /> {tab.label}
            </button>
          );
        })}
      </nav>

      {message && <p className="text-sm text-emerald-400">{message}</p>}
      {error && <p className="text-sm text-rose-400">{error}</p>}

      {activeTab === 'playback' && (
        <section className="grid grid-cols-1 xl:grid-cols-[1.7fr_1fr] gap-4 min-h-0 flex-1">
          <div className="rounded-2xl border border-slate-800 bg-black/90 overflow-hidden relative min-h-[420px]">
            {playerMode === 'raw' ? (
              <video
                ref={rawVideoRef}
                src={rawVideoUrl}
                className="w-full h-full object-contain"
                controls
                autoPlay
                muted
                playsInline
                preload="metadata"
              />
            ) : hasPreprocessed ? (
              <video
                ref={analyzedVideoRef}
                src={analyzedVideoUrl}
                className="w-full h-full object-contain"
                controls
                autoPlay
                muted
                playsInline
                preload="metadata"
              />
            ) : (
              <div className="h-full w-full flex items-center justify-center p-6 text-center text-slate-300">
                <div>
                  <p className="text-base font-semibold text-slate-100">No preprocessed overlay video yet</p>
                  <p className="text-sm mt-2">Run preprocess once to generate an annotated playback file and prepopulate timeline and gallery.</p>
                </div>
              </div>
            )}
            {playerMode === 'analyzed' && (
              <div className="absolute inset-0 pointer-events-none">
                {heatmapPoints.slice(0, 120).map((point, index) => {
                  const [x, y, w] = point;
                  const alpha = Math.max(0.1, Math.min(0.65, w));
                  return (
                    <div
                      key={`${x}-${y}-${index}`}
                      className="absolute rounded-full"
                      style={{
                        left: `${(x / 1020) * 100}%`,
                        top: `${(y / 600) * 100}%`,
                        width: `${6 + w * 12}px`,
                        height: `${6 + w * 12}px`,
                        background: `rgba(255, 90, 0, ${alpha})`,
                        filter: 'blur(1px)',
                        transform: 'translate(-50%, -50%)',
                      }}
                    />
                  );
                })}
              </div>
            )}
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-900 p-4 overflow-auto">
            <div className="inline-flex rounded-lg border border-slate-700 bg-slate-950 p-1 mb-4 w-full">
              <button
                onClick={() => setPlayerMode('raw')}
                className={`flex-1 px-3 py-2 rounded text-sm font-semibold ${playerMode === 'raw' ? 'bg-slate-100 text-slate-900' : 'text-slate-300 hover:bg-slate-800'}`}
              >
                Smooth Player
              </button>
              <button
                onClick={() => setPlayerMode('analyzed')}
                className={`flex-1 px-3 py-2 rounded text-sm font-semibold ${playerMode === 'analyzed' ? 'bg-slate-100 text-slate-900' : 'text-slate-300 hover:bg-slate-800'}`}
              >
                Analyzed Overlay
              </button>
            </div>

            <div className="space-y-4">
              <div>
                <label className="text-sm text-slate-300">Confidence threshold: {confidenceThreshold.toFixed(2)}</label>
                <input
                  type="range"
                  min={0.1}
                  max={1}
                  step={0.01}
                  value={confidenceThreshold}
                  onChange={(e) => setConfidenceThreshold(Number(e.target.value))}
                  className="w-full mt-1 accent-cyan-400"
                />
              </div>

              <div>
                <label className="text-sm text-slate-300">Seek position</label>
                <input
                  type="range"
                  min={0}
                  max={100}
                  step={0.1}
                  value={seekPercent}
                  onChange={(e) => setSeekPercent(Number(e.target.value))}
                  onMouseUp={applySeek}
                  onTouchEnd={applySeek}
                  className="w-full mt-1 accent-cyan-400"
                />
                <p className="text-xs text-slate-400 mt-1">
                  {videoDurationSec > 0 ? `${appliedSeekSec.toFixed(2)}s / ${videoDurationSec.toFixed(2)}s` : 'No video metadata'}
                </p>
              </div>

              <div className="grid grid-cols-1 gap-3">
                <div>
                  <div className="flex items-center justify-between text-sm text-slate-300">
                    <span>Source FPS</span>
                    <span>{sourceFps.toFixed(2)}</span>
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap gap-2">
                <button onClick={applySeek} className="bg-slate-100 hover:bg-white text-slate-900 px-3 py-1.5 rounded-md text-sm font-semibold">Apply Seek</button>
                <button
                  onClick={preprocessVideo}
                  disabled={isBusy}
                  className="bg-slate-800 hover:bg-slate-700 text-slate-100 px-3 py-1.5 rounded-md text-sm font-semibold disabled:opacity-50 inline-flex items-center gap-1"
                >
                  <Gauge size={14} /> Preprocess Overlay
                </button>
                <button onClick={() => setStreamNonce((prev) => prev + 1)} className="bg-cyan-400 hover:bg-cyan-300 text-slate-950 px-3 py-1.5 rounded-md text-sm font-semibold">
                  Reload Playback
                </button>
              </div>
            </div>
          </div>
        </section>
      )}

      {activeTab === 'timeline' && (
        <section className="rounded-2xl border border-slate-800 bg-slate-900 p-5 overflow-auto flex-1">
          <h3 className="text-lg text-slate-100 font-semibold mb-3">Entry / Exit Timeline</h3>
          <p className="text-sm text-slate-400 mb-4">Click any event to jump playback directly to its timestamp.</p>
          <div className="space-y-2">
            {entryExitEvents.length === 0 && <p className="text-slate-400">No entry/exit events yet. Run preprocess to populate timeline.</p>}
            {entryExitEvents.map((event) => (
              <button
                key={event.id}
                onClick={() => jumpToEvent(event)}
                className="w-full text-sm border border-slate-700 bg-slate-800 rounded-lg px-4 py-3 flex items-center justify-between hover:border-cyan-500"
              >
                <span className="text-slate-200 text-left">
                  {event.direction?.toUpperCase()} | ID {event.trackId ?? '-'} | T+{(event.videoSec || 0).toFixed(2)}s
                </span>
                <span className="text-cyan-300">Jump</span>
              </button>
            ))}
          </div>
        </section>
      )}

      {activeTab === 'sources' && (
        <section className="rounded-2xl border border-slate-800 bg-slate-900 p-5 overflow-auto flex-1">
          <h3 className="text-lg text-slate-100 font-semibold mb-4">Video Sources</h3>
          <div className="flex flex-wrap items-center gap-2 mb-4">
            <input type="file" accept="video/*" onChange={(e) => setUploadFile(e.target.files?.[0] || null)} className="text-sm text-slate-300" />
            <button
              onClick={uploadVideo}
              disabled={isBusy}
              className="bg-slate-100 hover:bg-white text-slate-900 px-3 py-1.5 rounded-md text-sm font-semibold flex items-center gap-1 disabled:opacity-50"
            >
              <Upload size={14} /> Upload Video
            </button>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
            {videos.length === 0 && <p className="text-slate-400">No uploaded videos yet.</p>}
            {videos.map((video) => (
              <button
                key={video.name}
                onClick={() => selectVideo(video.name)}
                disabled={isBusy}
                className={`text-left border rounded-lg px-4 py-3 ${video.name === activeVideo ? 'border-cyan-400 bg-cyan-950/30 text-white' : 'border-slate-700 bg-slate-800 text-slate-300 hover:border-slate-500'}`}
              >
                <div className="font-medium truncate">{video.name}</div>
                <div className="text-xs text-slate-500 mt-1">{(video.size / (1024 * 1024)).toFixed(2)} MB</div>
              </button>
            ))}
          </div>
        </section>
      )}

      {activeTab === 'gallery' && (
        <section className="rounded-2xl border border-slate-800 bg-slate-900 p-5 overflow-auto flex-1">
          <h3 className="text-lg text-slate-100 font-semibold mb-4">Person Gallery</h3>
          <div className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-6 gap-3">
            {gallery.map((person) => (
              <button
                key={person.id}
                onClick={() => runReId(person.id)}
                className={`rounded-lg border p-2 text-left transition-colors ${selectedPerson === person.id ? 'border-cyan-400 bg-slate-800' : 'border-slate-700 bg-slate-900 hover:border-slate-500'}`}
              >
                <div className="aspect-square w-full bg-slate-800 rounded overflow-hidden mb-2">
                  {person.thumbnailBase64 ? (
                    <img src={`data:image/jpeg;base64,${person.thumbnailBase64}`} alt={`Person ${person.id}`} className="w-full h-full object-cover" />
                  ) : (
                    <div className="w-full h-full flex items-center justify-center text-slate-500 text-xs">No thumb</div>
                  )}
                </div>
                <div className="text-xs text-slate-300">ID: {person.id}</div>
                <div className="text-xs text-slate-500">Conf: {(person.confidence * 100).toFixed(1)}%</div>
              </button>
            ))}
          </div>
        </section>
      )}

      {activeTab === 'reid' && (
        <section className="grid grid-cols-1 lg:grid-cols-2 gap-4 flex-1 min-h-0">
          <div className="rounded-2xl border border-slate-800 bg-slate-900 p-5 overflow-auto">
            <h3 className="text-lg text-slate-100 font-semibold mb-3">Select Person</h3>
            <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
              {gallery.map((person) => (
                <button
                  key={person.id}
                  onClick={() => runReId(person.id)}
                  className={`rounded-lg border p-2 text-left ${selectedPerson === person.id ? 'border-cyan-400 bg-slate-800' : 'border-slate-700 bg-slate-900 hover:border-slate-500'}`}
                >
                  <div className="aspect-square w-full bg-slate-800 rounded overflow-hidden mb-2">
                    {person.thumbnailBase64 ? (
                      <img src={`data:image/jpeg;base64,${person.thumbnailBase64}`} alt={`Person ${person.id}`} className="w-full h-full object-cover" />
                    ) : (
                      <div className="w-full h-full flex items-center justify-center text-slate-500 text-xs">No thumb</div>
                    )}
                  </div>
                  <div className="text-xs text-slate-300">ID: {person.id}</div>
                </button>
              ))}
            </div>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-900 p-5 overflow-auto">
            <h3 className="text-lg text-slate-100 font-semibold mb-3">ReID Matches</h3>
            {matches.length === 0 && <p className="text-sm text-slate-400">Pick a person to run match search.</p>}
            <div className="space-y-2">
              {matches.map((match) => (
                <div key={`match-${match.id}`} className="border border-slate-700 bg-slate-800 rounded-lg px-3 py-2 flex items-center gap-3">
                  <div className="h-12 w-12 rounded bg-slate-700 overflow-hidden shrink-0">
                    {match.thumbnailBase64 && (
                      <img src={`data:image/jpeg;base64,${match.thumbnailBase64}`} alt={`Match ${match.id}`} className="w-full h-full object-cover" />
                    )}
                  </div>
                  <div className="text-sm">
                    <div className="text-slate-200">ID {match.id}</div>
                    <div className="text-slate-300">Match: {(match.matchConfidence * 100).toFixed(2)}%</div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
