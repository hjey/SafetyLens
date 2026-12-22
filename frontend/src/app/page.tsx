'use client';

import { useEffect, useMemo, useState } from 'react';
import SkeletonView from '@/components/SkeletonView';
import { fetchEvents, fetchEvent, EventSummary, EventDetail } from '@/lib/api';

const fmtTime = (s: string | null) =>
    s
        ? new Date(s).toLocaleString('en-GB', {
            year: 'numeric', month: '2-digit', day: '2-digit',
            hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false,
        })
        : '-';

const fmtPct = (v: number | null) => (v != null ? `${(v * 100).toFixed(1)}%` : '-');
const fmtNum = (v: number | null, digits: number, unit: string) =>
    v != null ? `${v.toFixed(digits)} ${unit}` : '-';

const pad = (n: number) => String(n).padStart(2, '0');

// skeleton file name from detection time (local): sk_YYYYMMDD_HHMMSS_<id8>.json
const skeletonFileName = (detectedAt: string | null, eventId: string) => {
    const d = detectedAt ? new Date(detectedAt) : new Date();
    const stamp = `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}_${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
    return `sk_${stamp}_${eventId.slice(0, 8)}.json`;
};

const downloadSkeleton = (frames: number[][][], name: string) => {
    const url = URL.createObjectURL(new Blob([JSON.stringify(frames)], { type: 'application/json' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = name;
    link.click();
    URL.revokeObjectURL(url);
};

const avg = (xs: (number | null)[]) => {
    const v = xs.filter((x): x is number => x != null);
    return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
};

function Row({ label, value }: { label: string; value: React.ReactNode }) {
    return (
        <>
            <dt className="text-gray-400">{label}</dt>
            <dd className="truncate text-right tabular-nums">{value}</dd>
        </>
    );
}

export default function Page() {
    const [events, setEvents] = useState<EventSummary[]>([]);
    const [selectedId, setSelectedId] = useState<string | null>(null);
    const [detail, setDetail] = useState<EventDetail | null>(null);
    const [online, setOnline] = useState(true);

    // List: refresh every 3 seconds
    useEffect(() => {
        const load = async () => {
            try {
                setEvents(await fetchEvents());
                setOnline(true);
            } catch {
                setOnline(false);
            }
        };
        load();
        const timer = setInterval(load, 3000);
        return () => clearInterval(timer);
    }, []);

    // Detail: load once on selection
    useEffect(() => {
        if (!selectedId) {
            setDetail(null);
            return;
        }
        fetchEvent(selectedId).then(setDetail).catch(() => setDetail(null));
    }, [selectedId]);

    // Summary of the stored events
    const summary = useMemo(
        () => ({
            count: events.length,
            latest: events[0]?.detected_at ?? null,
            confidence: avg(events.map((e) => e.confidence)),
            latency: avg(events.map((e) => e.latency_ms)),
            duration: avg(events.map((e) => e.duration_s)),
            devices: Array.from(new Set(events.map((e) => e.device_id).filter(Boolean))),
            backends: Array.from(new Set(events.map((e) => e.backend).filter(Boolean))),
        }),
        [events]
    );

    // Facts about the selected event's skeleton payload
    const payload = useMemo(() => {
        const frames = detail?.skeleton?.length ?? null;
        const bytes = detail?.skeleton ? JSON.stringify(detail.skeleton).length : null;
        const fps = frames && detail?.duration_s ? frames / detail.duration_s : null;
        return { frames, bytes, fps };
    }, [detail]);

    return (
        <div className="mx-auto flex min-h-screen max-w-6xl flex-col px-6 py-6 text-slate-800 md:h-screen">
            <header className="mb-4 flex items-start justify-between">
                <div>
                    <h1 className="text-2xl font-bold tracking-wider text-gray-700">SafetyLens</h1>
                    <p className="mt-1 text-sm text-gray-500">
                        Shows only skeletons and metadata of events detected on the edge. Raw video never reaches this screen.
                    </p>
                </div>
                <span
                    className={`rounded-full px-3 py-1 text-xs font-medium ${online ? 'bg-emerald-100 text-emerald-700' : 'bg-red-100 text-red-700'
                        }`}
                >
                    {online ? 'Server connected' : 'Server disconnected'}
                </span>
            </header>

            <main className="grid min-h-0 flex-1 gap-6 md:grid-cols-[1fr_1.2fr]">
                {/* Left column: event list + data info */}
                <div className="grid min-h-0 gap-6 md:grid-rows-[minmax(0,1fr)_auto]">
                    <section className="flex min-h-0 flex-col rounded-xl bg-white shadow-lg">
                        <h2 className="border-b px-4 py-3 text-sm font-semibold text-gray-600">
                            Recent events ({events.length})
                        </h2>
                        {events.length === 0 ? (
                            <p className="px-4 py-10 text-center text-sm text-gray-400">
                                No events detected yet
                            </p>
                        ) : (
                            <ul className="max-h-80 flex-1 divide-y overflow-y-auto md:max-h-none">
                                {events.map((ev) => (
                                    <li key={ev.event_id}>
                                        <button
                                            onClick={() => setSelectedId(ev.event_id)}
                                            className={`w-full px-4 py-3 text-left transition hover:bg-gray-50 ${selectedId === ev.event_id ? 'bg-gray-100' : ''
                                                }`}
                                        >
                                            <div className="flex items-baseline justify-between">
                                                <span className="text-sm font-medium">{fmtTime(ev.detected_at)}</span>
                                                <span className="text-sm tabular-nums text-gray-600">{fmtPct(ev.confidence)}</span>
                                            </div>
                                            <div className="mt-0.5 text-xs text-gray-400">
                                                {ev.device_id ?? '-'} · {ev.backend ?? '-'}
                                            </div>
                                        </button>
                                    </li>
                                ))}
                            </ul>
                        )}
                    </section>

                    <section className="rounded-xl bg-white shadow-lg">
                        <h2 className="border-b px-4 py-3 text-sm font-semibold text-gray-600">Data info</h2>
                        <dl className="grid grid-cols-2 gap-x-4 gap-y-1.5 p-4 text-sm">
                            <Row label="Stored events" value={summary.count} />
                            <Row label="Latest detection" value={fmtTime(summary.latest)} />
                            <Row label="Avg. confidence" value={fmtPct(summary.confidence)} />
                            <Row label="Avg. inference latency" value={fmtNum(summary.latency, 1, 'ms')} />
                            <Row label="Avg. clip length" value={fmtNum(summary.duration, 1, 's')} />
                            <Row label="Devices" value={summary.devices.join(', ') || '-'} />
                            <Row label="Backends" value={summary.backends.join(', ') || '-'} />
                            {detail && (
                                <>
                                    <Row label="Selected: frames" value={payload.frames ?? '-'} />
                                    <Row label="Selected: frame rate" value={fmtNum(payload.fps, 1, 'fps')} />
                                    <Row
                                        label="Selected: skeleton size"
                                        value={payload.bytes != null ? `${(payload.bytes / 1024).toFixed(1)} KB` : '-'}
                                    />
                                    <Row label="Selected: stored as" value="PostgreSQL events table (JSON)" />
                                    <Row
                                        label="Selected: file name"
                                        value={skeletonFileName(detail.detected_at, detail.event_id)}
                                    />
                                </>
                            )}
                        </dl>
                    </section>
                </div>

                {/* Right column: detail */}
                <section className="min-h-0 overflow-y-auto rounded-xl bg-white shadow-lg">
                    <h2 className="border-b px-4 py-3 text-sm font-semibold text-gray-600">Detail</h2>
                    {!detail ? (
                        <p className="px-4 py-10 text-center text-sm text-gray-400">
                            Select an event on the left
                        </p>
                    ) : (
                        <div className="p-4">
                            <SkeletonView frames={detail.skeleton} />
                            <dl className="mt-4 grid grid-cols-2 gap-x-4 gap-y-2 text-sm">
                                <Row label="Event ID" value={detail.event_id} />
                                <Row label="Detected at" value={fmtTime(detail.detected_at)} />
                                <Row label="Confidence" value={fmtPct(detail.confidence)} />
                                <Row label="Inference backend" value={detail.backend ?? '-'} />
                                <Row label="Inference latency" value={fmtNum(detail.latency_ms, 1, 'ms')} />
                                <Row label="Clip length" value={fmtNum(detail.duration_s, 1, 's')} />
                            </dl>
                            {detail.skeleton && (
                                <button
                                    onClick={() =>
                                        downloadSkeleton(detail.skeleton!, skeletonFileName(detail.detected_at, detail.event_id))
                                    }
                                    className="mt-4 rounded-lg border px-3 py-1.5 text-sm text-gray-600 transition hover:bg-gray-50"
                                >
                                    Download skeleton JSON
                                </button>
                            )}
                        </div>
                    )}
                </section>
            </main>

            <footer className="mt-4 text-center text-sm text-gray-500">
                &copy; 2026 Hjey Website. All rights reserved.
            </footer>
        </div>
    );
}