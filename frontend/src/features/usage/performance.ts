import type { OutputPerformance, StreamTiming } from '@/api/usageRecords'

export interface UsagePerformanceTiming {
  stream_timing?: StreamTiming | null
  status?: string | null
  status_code?: number | null
  error_message?: string | null
}

interface OutputSpeed {
  tps: number
  lowerBound: boolean
}

// Magpie 6346f383, usage.DecodeOf and usage/page.js's ledRowSpeed / ledFloor_
// for gateway traffic. Session-file estimates do not apply to gateway requests.
function gatewayOutputSpeed(perf: OutputPerformance): OutputSpeed | null {
  const out = perf.output_tokens
  const duration = perf.duration_ms
  if (!Number.isSafeInteger(out) || out <= 0 || !Number.isSafeInteger(duration) || duration <= 0) return null

  const ttft = perf.ttft_ms ?? 0
  const text = perf.first_text_ms ?? 0
  const reasoning = perf.reasoning_tokens ?? 0
  const firstReasoning = perf.first_reasoning_ms ?? 0
  const flow = perf.flow_ms ?? 0
  const answer = out - reasoning
  const hiddenReasoning = reasoning > 0 && firstReasoning <= 0
  const start = hiddenReasoning ? text : (firstReasoning > 0 ? Math.min(ttft, firstReasoning) : ttft)
  const tokens = hiddenReasoning ? answer : out
  const window = duration - start
  const tail = duration - (reasoning > 0 && text > 0 ? text : ttft)
  const heldAnswer = flow > 0 && flow * 4 < tail
  const heldShort = window < 1000 && start > 4 * window
  const heldAfterThinking = reasoning > 0 && text > 0 && answer * (text - ttft) > 20 * reasoning * tail
  const unknownStart = perf.reasoning_hidden && text <= 0 && firstReasoning <= 0

  if (ttft > 0 && start > 0 && !unknownStart && reasoning <= out && tokens > 0 &&
      window >= 100 && tokens * 1000 <= 10000 * window &&
      !heldAnswer && !heldShort && !heldAfterThinking) {
    return { tps: tokens / (window / 1000), lowerBound: false }
  }

  const afterFirst = duration - ttft
  if (ttft > 0 && reasoning > 0 && text <= 0 && answer >= 100 && afterFirst >= 1000 &&
      answer * 1000 <= 10000 * afterFirst && !(flow > 0 && flow * 4 < afterFirst)) {
    return { tps: answer / (afterFirst / 1000), lowerBound: true }
  }
  if (out >= 1000 && duration >= 1000 && out * 1000 <= 10000 * duration) {
    return { tps: out / (duration / 1000), lowerBound: true }
  }
  return null
}

export function formatMeasuredOutputRate(record: UsagePerformanceTiming): string {
  const performance = record.stream_timing?.output_performance
  if (!performance) return '—'
  if (record.status && record.status !== 'completed') return '—'
  if ((record.status_code ?? 0) >= 400 || record.error_message) return '—'
  const speed = gatewayOutputSpeed(performance)
  if (!speed) return '—'
  return `${speed.lowerBound ? '≥' : ''}${Math.round(speed.tps).toLocaleString()} tps`
}
