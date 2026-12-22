// frontend/src/lib/api.ts
const BASE_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export interface EventSummary {
    event_id: string;
    device_id: string | null;
    detected_at: string | null;
    confidence: number | null;
    backend: string | null;
    latency_ms: number | null;
    duration_s: number | null;
}

export interface EventDetail extends EventSummary {
    skeleton: number[][][] | null; // [프레임][33개 관절][x, y, z, 가시성]
}

async function getJson<T>(path: string): Promise<T> {
    // 백엔드 라우터 프리픽스(/backend) 포함
    const response = await fetch(`${BASE_URL}/backend${path}`, { cache: "no-store" });
    if (!response.ok) {
        const text = await response.text().catch(() => "");
        throw new Error(`HTTP ${response.status} ${response.statusText} - ${text}`);
    }
    return response.json();
}

export const fetchEvents = () => getJson<EventSummary[]>("/events");
export const fetchEvent = (id: string) =>
    getJson<EventDetail>(`/events/${encodeURIComponent(id)}`);