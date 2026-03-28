import { create } from 'zustand';
import { io, Socket } from 'socket.io-client';

const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000';

interface AppState {
  activeCases: number;
  totalIdentified: number;
  sourcesProcessed: number;
  gpuLoad: number;
  fps: number;
  inferenceMs: number;
  chainLedgerEntries: number;
  inCount: number;
  outCount: number;
  socket: Socket | null;
  connectSocket: () => void;
  disconnectSocket: () => void;
  fetchDashboard: () => Promise<void>;
  updateKPIs: (data: Partial<AppState>) => void;
}

export const useStore = create<AppState>((set) => ({
  activeCases: 0,
  totalIdentified: 0,
  sourcesProcessed: 0,
  gpuLoad: 0,
  fps: 0,
  inferenceMs: 0,
  chainLedgerEntries: 0,
  inCount: 0,
  outCount: 0,
  socket: null,
  connectSocket: () => {
    const existing = useStore.getState().socket;
    if (existing) {
      return;
    }

    const created: Socket = io(API_BASE, {
      transports: ['websocket'],
    });
    set((state) => ({ ...state, socket: created }));
    
    created.on('connect', () => {
      console.log('Connected to GPU cluster websocket');
    });

    created.on('kpi_update', (data: Partial<AppState>) => {
      set((state) => ({ ...state, ...data }));
    });

    created.on('tracking_update', (data: { in_count: number; out_count: number; total_identified?: number; events?: number; processing_load?: number; inference_ms?: number; fps?: number }) => {
      set((state) => ({
        ...state,
        inCount: data.in_count,
        outCount: data.out_count,
        totalIdentified: data.total_identified ?? state.totalIdentified,
        sourcesProcessed: data.events ?? state.sourcesProcessed,
        gpuLoad: data.processing_load ?? state.gpuLoad,
        inferenceMs: data.inference_ms ?? state.inferenceMs,
        fps: data.fps ?? state.fps,
      }));
    });
  },
  disconnectSocket: () => {
    set((state) => {
      if (state.socket) {
        state.socket.disconnect();
      }
      return { ...state, socket: null };
    });
  },
  fetchDashboard: async () => {
    const response = await fetch(`${API_BASE}/api/dashboard`);
    if (!response.ok) {
      throw new Error('Failed to fetch dashboard data');
    }
    const data = await response.json();
    set((state) => ({ ...state, ...data }));
  },
  updateKPIs: (data) => set((state) => ({ ...state, ...data })),
}));