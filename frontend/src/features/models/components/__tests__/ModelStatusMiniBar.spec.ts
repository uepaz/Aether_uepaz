import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { createApp, h, nextTick, type App } from 'vue'
import ModelStatusMiniBar from '../ModelStatusMiniBar.vue'
import type { ModelRuntimeStatus } from '@/api/global-models'
import { setI18nLocale } from '@/i18n'

function createStatus(overrides: Partial<ModelRuntimeStatus> = {}): ModelRuntimeStatus {
  const segments = overrides.segments ?? 12
  return {
    status: 'healthy',
    lookback_hours: 6,
    segments,
    has_traffic: false,
    success_rate: null,
    avg_latency_ms: null,
    buckets: Array.from({ length: segments }, (_, index) => ({
      status: 'healthy' as const,
      from_unix_ms: 1_700_000_000_000 + index * 1_800_000,
      to_unix_ms: 1_700_000_000_000 + (index + 1) * 1_800_000,
      has_traffic: false,
      success_rate: null,
      avg_latency_ms: null,
    })),
    ...overrides,
  }
}

describe('ModelStatusMiniBar', () => {
  let app: App<Element> | null = null
  let container: HTMLDivElement | null = null

  beforeEach(() => {
    setI18nLocale('zh-CN')
  })

  afterEach(() => {
    app?.unmount()
    container?.remove()
    app = null
    container = null
  })

  async function mountMiniBar(props: Record<string, unknown>) {
    container = document.createElement('div')
    document.body.appendChild(container)
    app = createApp({
      render: () => h(ModelStatusMiniBar, props),
    })
    app.mount(container)
    await nextTick()
    return container
  }

  it('renders idle active model as all green without fallback warning text', async () => {
    const el = await mountMiniBar({
      status: createStatus(),
      isActive: true,
      mode: 'user',
    })

    expect(el.textContent).toContain('正常')
    const bars = Array.from(el.querySelectorAll('[data-bucket-status]'))
    expect(bars).toHaveLength(12)
    expect(bars.every(bar => bar.getAttribute('data-bucket-status') === 'healthy')).toBe(true)
    expect(el.querySelector('button[data-testid="model-status-mini-bar"]')).toBeNull()
  })

  it('renders degraded and unhealthy bucket colors without inline percentage text', async () => {
    const status = createStatus({
      status: 'degraded',
      has_traffic: true,
      success_rate: 0.875,
      request_count: 16,
      failed_count: 2,
    })
    status.buckets[10] = { ...status.buckets[10], status: 'unhealthy', has_traffic: true, success_rate: 0.5 }
    status.buckets[11] = { ...status.buckets[11], status: 'degraded', has_traffic: true, success_rate: 0.85 }

    const el = await mountMiniBar({
      status,
      isActive: true,
      mode: 'admin',
      interactive: true,
    })

    expect(el.textContent).toContain('波动')
    expect(el.textContent).not.toContain('87.5%')
    const bars = Array.from(el.querySelectorAll('[data-bucket-status]'))
    expect(bars[10].getAttribute('data-bucket-status')).toBe('unhealthy')
    expect(bars[11].getAttribute('data-bucket-status')).toBe('degraded')
    expect(el.querySelector('button[data-testid="model-status-mini-bar"]')).not.toBeNull()
  })

  it('renders disabled fallback when status is missing and model is inactive', async () => {
    const el = await mountMiniBar({
      status: null,
      isActive: false,
      mode: 'admin',
    })

    expect(el.textContent).toContain('已禁用')
    const bars = Array.from(el.querySelectorAll('[data-bucket-status]'))
    expect(bars).toHaveLength(12)
    expect(bars.every(bar => bar.getAttribute('data-bucket-status') === 'disabled')).toBe(true)
  })

  it('renders unavailable state distinctly from healthy', async () => {
    const el = await mountMiniBar({
      status: createStatus({
        status: 'unavailable',
        unavailable_reason: 'all_keys_circuit_open',
        buckets: Array.from({ length: 12 }, () => ({
          status: 'unavailable',
          from_unix_ms: 0,
          to_unix_ms: 0,
          has_traffic: false,
          success_rate: null,
          avg_latency_ms: null,
        })),
      }),
      isActive: true,
      mode: 'admin',
    })

    expect(el.textContent).toContain('不可用')
    const bars = Array.from(el.querySelectorAll('[data-bucket-status]'))
    expect(bars.every(bar => bar.getAttribute('data-bucket-status') === 'unavailable')).toBe(true)
  })

  it('renders unknown status when aggregation failed', async () => {
    const el = await mountMiniBar({
      status: createStatus({
        status: 'unknown',
        buckets: Array.from({ length: 12 }, () => ({
          status: 'unknown',
          from_unix_ms: 0,
          to_unix_ms: 0,
          has_traffic: false,
          success_rate: null,
          avg_latency_ms: null,
        })),
      }),
      isActive: true,
      mode: 'user',
    })

    expect(el.textContent).toContain('状态未知')
    const bars = Array.from(el.querySelectorAll('[data-bucket-status]'))
    expect(bars.every(bar => bar.getAttribute('data-bucket-status') === 'unknown')).toBe(true)
  })

  it('emits reset when admin inline reset button is clicked', async () => {
    let resetCount = 0
    const el = await mountMiniBar({
      status: createStatus({ status: 'unhealthy', has_traffic: true }),
      isActive: true,
      mode: 'admin',
      interactive: true,
      showReset: true,
      onReset: () => { resetCount += 1 },
    })

    const resetButton = el.querySelector<HTMLButtonElement>('[data-testid="model-status-reset-button"]')
    expect(resetButton).not.toBeNull()
    resetButton!.click()
    await nextTick()
    expect(resetCount).toBe(1)
  })
})
