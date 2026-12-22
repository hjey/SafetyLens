// frontend/src/components/SkeletonView.tsx
'use client';

import { useEffect, useState } from 'react';

// MediaPipe Pose의 33개 관절 연결
const CONNECTIONS: [number, number][] = [
    [0, 1], [1, 2], [2, 3], [3, 7], [0, 4], [4, 5], [5, 6], [6, 8], [9, 10],
    [11, 12], [11, 13], [13, 15], [15, 17], [15, 19], [15, 21], [17, 19],
    [12, 14], [14, 16], [16, 18], [16, 20], [16, 22], [18, 20],
    [11, 23], [12, 24], [23, 24], [23, 25], [24, 26], [25, 27], [26, 28],
    [27, 29], [28, 30], [29, 31], [30, 32], [27, 31], [28, 32],
];

const VISIBLE = 0.5;

export default function SkeletonView({ frames }: { frames: number[][][] | null }) {
    const [idx, setIdx] = useState(0);

    useEffect(() => {
        setIdx(0);
        if (!frames || frames.length < 2) return;
        const timer = setInterval(() => setIdx((i) => (i + 1) % frames.length), 100);
        return () => clearInterval(timer);
    }, [frames]);

    if (!frames || frames.length === 0) {
        return (
            <div className="flex aspect-square items-center justify-center rounded-lg bg-slate-100 text-sm text-slate-400">
                No skeleton data
            </div>
        );
    }

    const pts = frames[Math.min(idx, frames.length - 1)];

    return (
        <div>
            <svg viewBox="0 0 1 1" className="aspect-square w-full rounded-lg bg-slate-900">
                {CONNECTIONS.map(([a, b], i) =>
                    pts[a] && pts[b] && pts[a][3] > VISIBLE && pts[b][3] > VISIBLE ? (
                        <line
                            key={i}
                            x1={pts[a][0]} y1={pts[a][1]}
                            x2={pts[b][0]} y2={pts[b][1]}
                            stroke="#38bdf8" strokeWidth={0.008} strokeLinecap="round"
                        />
                    ) : null
                )}
                {pts.map((p, i) =>
                    p[3] > VISIBLE ? <circle key={i} cx={p[0]} cy={p[1]} r={0.01} fill="#f8fafc" /> : null
                )}
            </svg>
            <p className="mt-2 text-right text-xs tabular-nums text-slate-400">
                Frame {Math.min(idx, frames.length - 1) + 1} / {frames.length}
            </p>
        </div>
    );
}