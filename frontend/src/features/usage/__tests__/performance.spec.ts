import { describe, expect, it } from 'vitest'
import type { OutputPerformance } from '@/api/usageRecords'
import { formatMeasuredOutputRate } from '../performance'

const baseline: OutputPerformance = { output_tokens: 300, duration_ms: 4000, ttft_ms: 1000 }

function speed(facts: Partial<OutputPerformance>, status = 'completed') {
  return formatMeasuredOutputRate({ status, stream_timing: { output_performance: { ...baseline, ...facts } } })
}

describe('gateway output speed', () => {
  it('times all billed output from the first content or earlier reasoning marker to upstream finish', () => {
    expect(speed({})).toBe('100 tps')
    expect(speed({ reasoning_tokens: 200, first_reasoning_ms: 500, first_text_ms: 1500 })).toBe('86 tps')
    expect(speed({ reasoning_tokens: 200, first_reasoning_ms: 500, reasoning_hidden: true })).toBe('86 tps')
    expect(speed({ reasoning_tokens: 200, first_text_ms: 2000 })).toBe('50 tps')
    expect(speed({ output_tokens: 40, reasoning_hidden: true })).toBe('—')
  })

  it('applies the decode-window and burst thresholds with inclusive boundaries', () => {
    expect(speed({ output_tokens: 10, ttft_ms: 20, duration_ms: 119 })).toBe('—')
    expect(speed({ output_tokens: 10, ttft_ms: 20, duration_ms: 120 })).toBe('100 tps')
    expect(speed({ output_tokens: 1000, ttft_ms: 20, duration_ms: 120 })).toBe('10,000 tps')
    expect(speed({ output_tokens: 1001, ttft_ms: 20, duration_ms: 120 })).toBe('—')
    expect(speed({ flow_ms: 749 })).toBe('—')
    expect(speed({ flow_ms: 750 })).toBe('100 tps')
    expect(speed({ ttft_ms: 801, duration_ms: 1001 })).toBe('—')
    expect(speed({ ttft_ms: 800, duration_ms: 1000 })).toBe('1,500 tps')
    expect(speed({ output_tokens: 211, reasoning_tokens: 10, first_text_ms: 2000, duration_ms: 3000 })).toBe('—')
    expect(speed({ output_tokens: 210, reasoning_tokens: 10, first_text_ms: 2000, duration_ms: 3000 })).toBe('200 tps')
  })

  it('uses the answer lower bound before the whole-request lower bound', () => {
    expect(speed({ reasoning_tokens: 200 })).toBe('≥33 tps')
    expect(speed({ reasoning_tokens: 201 })).toBe('—')
    expect(speed({ reasoning_tokens: 200, duration_ms: 1999 })).toBe('—')
    expect(speed({ reasoning_tokens: 200, flow_ms: 749 })).toBe('—')
    expect(speed({ output_tokens: 1500, reasoning_tokens: 900, flow_ms: 1 })).toBe('≥375 tps')
    expect(speed({ output_tokens: 1000, ttft_ms: null })).toBe('≥250 tps')
    expect(speed({ output_tokens: 999, ttft_ms: null })).toBe('—')
    expect(speed({ output_tokens: 1000, duration_ms: 999, ttft_ms: null })).toBe('—')
    expect(speed({ output_tokens: 10001, duration_ms: 1000, ttft_ms: null })).toBe('—')
  })

  it.each(['pending', 'streaming', 'failed', 'cancelled'])('shows no exact or floor speed while %s', status => {
    expect(speed({}, status)).toBe('—')
    expect(speed({ output_tokens: 1000, ttft_ms: null }, status)).toBe('—')
  })

  it('hides gateway speeds for an HTTP or protocol error even if the record lacks an explicit state', () => {
    const stream_timing = { output_performance: baseline }
    expect(formatMeasuredOutputRate({ stream_timing, status_code: 503 })).toBe('—')
    expect(formatMeasuredOutputRate({ stream_timing, status_code: 200, error_message: 'stream failed' })).toBe('—')
  })

  it('requires measured output even when a usage record has tokens and latency', () => {
    const row = { status: 'completed', output_tokens: 50, response_time_ms: 1000, first_byte_time_ms: 100 }
    expect(formatMeasuredOutputRate(row)).toBe('—')
    expect(formatMeasuredOutputRate({ ...row, stream_timing: { total_ms: 1000 } })).toBe('—')
  })
})
