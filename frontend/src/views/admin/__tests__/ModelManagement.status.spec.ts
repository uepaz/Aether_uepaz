import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createApp, nextTick, type App } from 'vue'
import type { GlobalModelResponse, ModelRuntimeStatus } from '@/api/global-models'
import { setI18nLocale } from '@/i18n'
import ModelManagement from '@/views/admin/ModelManagement.vue'

const apiMocks = vi.hoisted(() => ({
  listGlobalModels: vi.fn(),
  getGlobalModel: vi.fn(),
  updateGlobalModel: vi.fn(),
  deleteGlobalModel: vi.fn(),
  batchDeleteGlobalModels: vi.fn(),
  batchAssignToProviders: vi.fn(),
  getGlobalModelProviders: vi.fn(),
  updateModelStatusConfig: vi.fn(),
  resetGlobalModelStatus: vi.fn(),
  invalidateGlobalModelsListCache: vi.fn(),
  getModelsDevList: vi.fn(),
  getProvidersSummary: vi.fn(),
}))

const interactionMocks = vi.hoisted(() => ({
  confirm: vi.fn(),
  confirmDanger: vi.fn(),
  success: vi.fn(),
  error: vi.fn(),
}))

vi.mock('@/api/global-models', () => ({
  listGlobalModels: apiMocks.listGlobalModels,
  getGlobalModel: apiMocks.getGlobalModel,
  updateGlobalModel: apiMocks.updateGlobalModel,
  deleteGlobalModel: apiMocks.deleteGlobalModel,
  batchDeleteGlobalModels: apiMocks.batchDeleteGlobalModels,
  batchAssignToProviders: apiMocks.batchAssignToProviders,
  getGlobalModelProviders: apiMocks.getGlobalModelProviders,
  updateModelStatusConfig: apiMocks.updateModelStatusConfig,
  resetGlobalModelStatus: apiMocks.resetGlobalModelStatus,
  invalidateGlobalModelsListCache: apiMocks.invalidateGlobalModelsListCache,
}))

vi.mock('@/api/models-dev', () => ({
  getModelsDevList: apiMocks.getModelsDevList,
  getProviderLogoUrl: (providerId: string) => `https://models.dev/logos/${providerId}.svg`,
}))

vi.mock('@/api/endpoints/providers', () => ({
  getProvidersSummary: apiMocks.getProvidersSummary,
}))

vi.mock('@/composables/useConfirm', () => ({
  useConfirm: () => ({
    confirm: interactionMocks.confirm,
    confirmDanger: interactionMocks.confirmDanger,
  }),
}))

vi.mock('@/composables/useToast', () => ({
  useToast: () => ({
    success: interactionMocks.success,
    error: interactionMocks.error,
  }),
}))

vi.mock('@/composables/useClipboard', () => ({
  useClipboard: () => ({ copyToClipboard: vi.fn() }),
}))

vi.mock('@/features/models/components/GlobalModelFormDialog.vue', async () => {
  const { defineComponent } = await import('vue')
  return { default: defineComponent({ name: 'ChildStub', setup: () => () => null }) }
})
vi.mock('@/features/models/components/ModelDetailDrawer.vue', async () => {
  const { defineComponent } = await import('vue')
  return { default: defineComponent({ name: 'ChildStub', setup: () => () => null }) }
})
vi.mock('@/features/models/components/ExternalModelsAccessControl.vue', async () => {
  const { defineComponent } = await import('vue')
  return { default: defineComponent({ name: 'ChildStub', setup: () => () => null }) }
})
vi.mock('@/features/models/components/ModelBatchProvidersDialog.vue', async () => {
  const { defineComponent } = await import('vue')
  return { default: defineComponent({ name: 'ChildStub', setup: () => () => null }) }
})
vi.mock('@/features/models/components/ModelBatchManageDialog.vue', async () => {
  const { defineComponent } = await import('vue')
  return { default: defineComponent({ name: 'ChildStub', setup: () => () => null }) }
})
vi.mock('@/features/providers/components/ProviderModelFormDialog.vue', async () => {
  const { defineComponent } = await import('vue')
  return { default: defineComponent({ name: 'ChildStub', setup: () => () => null }) }
})

function makeStatus(status: ModelRuntimeStatus['status'], segments = 12): ModelRuntimeStatus {
  return {
    status,
    lookback_hours: 6,
    segments,
    has_traffic: status !== 'healthy',
    success_rate: status === 'unhealthy' ? 0.4 : null,
    avg_latency_ms: 420,
    request_count: status === 'unhealthy' ? 10 : 0,
    failed_count: status === 'unhealthy' ? 6 : 0,
    unavailable_reason: null,
    reset_at_unix_ms: null,
    buckets: Array.from({ length: segments }, () => ({
      status,
      from_unix_ms: 1_700_000_000_000,
      to_unix_ms: 1_700_001_800_000,
      has_traffic: status !== 'healthy',
      success_rate: status === 'unhealthy' ? 0.4 : null,
      avg_latency_ms: 420,
      request_count: status === 'unhealthy' ? 1 : 0,
      failed_count: status === 'unhealthy' ? 1 : 0,
    })),
  }
}

async function flushPromises() {
  await Promise.resolve()
  await nextTick()
  await Promise.resolve()
  await nextTick()
}

describe('ModelManagement model status column and reset action', () => {
  let app: App<Element> | null = null
  let container: HTMLDivElement | null = null

  beforeEach(() => {
    setI18nLocale('zh-CN')
    vi.clearAllMocks()
    apiMocks.getModelsDevList.mockResolvedValue({ models: [], providers: [] })
    apiMocks.getProvidersSummary.mockResolvedValue({ providers: [] })
  })

  afterEach(() => {
    app?.unmount()
    container?.remove()
    app = null
    container = null
  })

  it.each([
    { scenario: 'without an overlapping refresh', hasPendingRefresh: false },
    { scenario: 'when a stale refresh returns after the reset', hasPendingRefresh: true },
  ])('shows the reset status $scenario', async ({ hasPendingRefresh }) => {
    const model: GlobalModelResponse = {
      id: 'gm-1',
      name: 'gpt-4.1',
      display_name: 'GPT-4.1',
      is_active: true,
      default_tiered_pricing: {
        tiers: [{
          up_to: null,
          input_price_per_1m: 2,
          output_price_per_1m: 8,
          cache_creation_price_per_1m: 2.5,
          cache_read_price_per_1m: 0.25,
        }],
      },
      provider_count: 2,
      active_provider_count: 2,
      usage_count: 42,
      model_status: makeStatus('unhealthy'),
      created_at: '2026-01-01T00:00:00Z',
    }

    const resetStatus = makeStatus('healthy')
    apiMocks.listGlobalModels
      .mockResolvedValueOnce({ models: [model], total: 1 })
      .mockResolvedValue({ models: [{ ...model, model_status: resetStatus }], total: 1 })
    apiMocks.resetGlobalModelStatus.mockResolvedValue({
      id: 'gm-1',
      reset_at_unix_ms: 1_700_003_600_000,
      model_status: resetStatus,
    })

    container = document.createElement('div')
    document.body.appendChild(container)
    app = createApp(ModelManagement)
    app.mount(container)
    await flushPromises()

    const headers = Array.from(container.querySelectorAll('thead th')).map(th => th.textContent?.trim())
    expect(headers).toEqual(['模型名称', '模型状态', '价格 ($/M)', '提供商', '调用次数', '启用状态', '操作'])
    expect(container.textContent).toContain('异常')

    const firstRow = container.querySelector('tbody tr')
    const statusCell = firstRow?.querySelectorAll('td')[1]
    const priceCell = firstRow?.querySelectorAll('td')[2]
    const actionsCell = firstRow?.querySelectorAll('td')[6]
    expect(priceCell?.textContent).toContain('输入')
    expect(priceCell?.textContent).toContain('2.00')
    expect(priceCell?.textContent).toContain('输出')
    expect(priceCell?.textContent).toContain('8.00')
    expect(priceCell?.textContent).toContain('缓存创建')
    expect(priceCell?.textContent).toContain('2.50')
    expect(priceCell?.textContent).toContain('读取')
    expect(priceCell?.textContent).toContain('0.25')

    const resetButton = statusCell?.querySelector<HTMLButtonElement>('[data-testid="model-reset-status-desktop-gm-1"]')
    expect(resetButton).not.toBeNull()
    expect(actionsCell?.querySelector('[data-testid="model-reset-status-desktop-gm-1"]')).toBeNull()

    let finishStaleRefresh: (() => void) | undefined
    if (hasPendingRefresh) {
      const stalePage = { models: [{ ...model }], total: 1 }
      apiMocks.listGlobalModels.mockReturnValueOnce(new Promise(resolve => {
        finishStaleRefresh = () => resolve(stalePage)
      }))
    }

    resetButton!.click()
    if (hasPendingRefresh) {
      const refreshButton = container.querySelector<HTMLButtonElement>('button[title="刷新"]')
      expect(refreshButton).not.toBeNull()
      refreshButton!.click()
    }
    await flushPromises()

    expect(apiMocks.resetGlobalModelStatus).toHaveBeenCalledWith('gm-1')
    expect(apiMocks.invalidateGlobalModelsListCache).toHaveBeenCalled()
    expect(interactionMocks.success).toHaveBeenCalled()

    if (hasPendingRefresh) {
      expect(apiMocks.listGlobalModels.mock.calls.length).toBeGreaterThanOrEqual(2)
      finishStaleRefresh!()
      await flushPromises()
    }

    const currentRow = container.querySelector('[data-testid="model-reset-status-desktop-gm-1"]')?.closest('tr')
    expect(currentRow?.textContent).toContain('正常')
  })

  it('defaults to all models and filters by vendor logos like the create-model panel', async () => {
    const models: GlobalModelResponse[] = [
      {
        id: 'gm-claude',
        name: 'claude-sonnet-4-5',
        display_name: 'Claude Sonnet 4.5',
        is_active: true,
        default_tiered_pricing: { tiers: [{ up_to: null, input_price_per_1m: 3, output_price_per_1m: 15 }] },
        provider_count: 1,
        active_provider_count: 1,
        usage_count: 10,
        model_status: makeStatus('healthy'),
        created_at: '2026-01-01T00:00:00Z',
      },
      {
        id: 'gm-gpt',
        name: 'gpt-4.1',
        display_name: 'GPT-4.1',
        is_active: true,
        default_tiered_pricing: { tiers: [{ up_to: null, input_price_per_1m: 2, output_price_per_1m: 8 }] },
        provider_count: 1,
        active_provider_count: 1,
        usage_count: 20,
        model_status: makeStatus('healthy'),
        created_at: '2026-01-01T00:00:00Z',
      },
      {
        id: 'gm-custom',
        name: 'my-internal-model',
        display_name: 'My Internal Model',
        is_active: true,
        default_tiered_pricing: { tiers: [] },
        provider_count: 1,
        active_provider_count: 1,
        usage_count: 5,
        model_status: makeStatus('healthy'),
        created_at: '2026-01-01T00:00:00Z',
      },
    ]

    apiMocks.listGlobalModels.mockResolvedValue({ models, total: models.length })

    container = document.createElement('div')
    document.body.appendChild(container)
    app = createApp(ModelManagement)
    app.mount(container)
    await flushPromises()

    const filterBar = container.querySelector('[data-testid="model-vendor-filter-bar"]')
    expect(filterBar).not.toBeNull()

    const allTab = container.querySelector<HTMLButtonElement>('[data-testid="model-vendor-tab-__all__"]')
    const anthropicTab = container.querySelector<HTMLButtonElement>('[data-testid="model-vendor-tab-anthropic"]')
    const openaiTab = container.querySelector<HTMLButtonElement>('[data-testid="model-vendor-tab-openai"]')
    const otherTab = container.querySelector<HTMLButtonElement>('[data-testid="model-vendor-tab-__other__"]')
    expect(allTab?.getAttribute('aria-selected')).toBe('true')
    expect(anthropicTab).not.toBeNull()
    expect(openaiTab).not.toBeNull()
    expect(otherTab).not.toBeNull()
    expect(container.querySelectorAll('tbody tr')).toHaveLength(3)

    anthropicTab!.click()
    await nextTick()
    expect(anthropicTab?.getAttribute('aria-selected')).toBe('true')
    expect(container.querySelectorAll('tbody tr')).toHaveLength(1)
    expect(container.querySelector('tbody')?.textContent).toContain('Claude Sonnet 4.5')
    expect(container.querySelector('tbody')?.textContent).not.toContain('GPT-4.1')

    // Clicking active vendor again toggles back to All models
    anthropicTab!.click()
    await nextTick()
    expect(allTab?.getAttribute('aria-selected')).toBe('true')
    expect(container.querySelectorAll('tbody tr')).toHaveLength(3)
  })
})
