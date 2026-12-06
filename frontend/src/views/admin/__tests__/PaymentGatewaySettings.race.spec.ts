import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createApp, nextTick, type App } from 'vue'
import type { EpayGatewayConfig, PaymentGatewayProvider } from '@/api/billing'
import PaymentGatewaySettings from '../PaymentGatewaySettings.vue'

const epayGatewayApiMock = vi.hoisted(() => ({
  get: vi.fn(),
  update: vi.fn(),
  test: vi.fn(),
}))
const toastMock = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))

vi.mock('@/api/billing', () => ({ epayGatewayApi: epayGatewayApiMock }))
vi.mock('@/composables/useToast', () => ({ useToast: () => toastMock }))
vi.mock('@/utils/logger', () => ({ log: { error: vi.fn() } }))
vi.mock('@/components/ui', async () => {
  const { defineComponent, h } = await import('vue')
  const passthrough = defineComponent({
    inheritAttrs: false,
    setup: (_, { attrs, slots }) => () => h('div', attrs, slots.default?.()),
  })
  const button = defineComponent({
    inheritAttrs: false,
    props: { disabled: Boolean },
    setup: (props, { attrs, slots }) => () => h(
      'button',
      { ...attrs, disabled: props.disabled },
      slots.default?.()
    ),
  })
  const input = defineComponent({
    inheritAttrs: false,
    props: { modelValue: [String, Number] },
    emits: ['update:modelValue'],
    setup: (props, { attrs, emit }) => () => h('input', {
      ...attrs,
      value: props.modelValue ?? '',
      onInput: (event: Event) => emit('update:modelValue', (event.target as HTMLInputElement).value),
    }),
  })
  const switchComp = defineComponent({
    inheritAttrs: false,
    props: { modelValue: Boolean, disabled: Boolean },
    emits: ['update:modelValue'],
    setup: (props, { attrs, emit }) => () => h('input', {
      ...attrs,
      type: 'checkbox',
      checked: props.modelValue,
      disabled: props.disabled,
      onChange: (event: Event) => emit('update:modelValue', (event.target as HTMLInputElement).checked),
    }),
  })
  return {
    Badge: passthrough,
    Button: button,
    Card: passthrough,
    Input: input,
    Label: passthrough,
    Switch: switchComp,
  }
})
vi.mock('@/components/common', async () => {
  const { defineComponent, h } = await import('vue')
  return {
    LoadingState: defineComponent({
      setup: () => () => h('div', { 'data-testid': 'loading-state' }, 'loading'),
    }),
  }
})
vi.mock('@/components/layout', async () => {
  const { defineComponent, h } = await import('vue')
  return {
    PageContainer: defineComponent({ setup: (_, { slots }) => () => h('div', slots.default?.()) }),
    PageHeader: defineComponent({
      setup: (_, { slots }) => () => h('div', [slots.default?.(), slots.actions?.()]),
    }),
    CardSection: defineComponent({ setup: (_, { slots }) => () => h('section', slots.default?.()) }),
  }
})

const mountedApps: Array<{ app: App; root: HTMLElement }> = []

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

function gatewayConfig(
  provider: PaymentGatewayProvider,
  overrides: Partial<EpayGatewayConfig> = {}
): EpayGatewayConfig {
  return {
    provider,
    enabled: true,
    endpoint_url: provider === 'card_shop'
      ? 'https://shop.example.com/cards'
      : 'https://epay.example.com/submit.php',
    callback_base_url: null,
    merchant_id: provider === 'card_shop' ? '' : '10001',
    pay_currency: 'CNY',
    usd_exchange_rate: 7.2,
    min_recharge_usd: 1,
    channels: provider === 'card_shop'
      ? []
      : [{ channel: 'alipay', display_name: '支付宝', fee_rate: 0 }],
    refund_enabled: false,
    allow_user_refund: false,
    has_secret: provider !== 'card_shop',
    has_secret_keys: provider === 'card_shop' ? [] : ['merchant_key'],
    config: {},
    updated_at: 1700000000,
    ...overrides,
  }
}

async function flushPromises() {
  for (let i = 0; i < 10; i += 1) await Promise.resolve()
  await nextTick()
}

function mountSettings() {
  const root = document.createElement('div')
  document.body.append(root)
  const app = createApp(PaymentGatewaySettings)
  app.mount(root)
  mountedApps.push({ app, root })
  return { app, root }
}

beforeEach(() => {
  vi.resetAllMocks()
})

afterEach(() => {
  for (const { app, root } of mountedApps.splice(0)) {
    app.unmount()
    root.remove()
  }
  vi.restoreAllMocks()
})

describe('PaymentGatewaySettings provider switch race guards', () => {
  it('keeps the card shop selected until its save finishes and reads the saved address on return', async () => {
    const pendingSave = deferred<EpayGatewayConfig>()
    const newUrl = 'https://new-shop.example.com/cards'
    let savedConfig = gatewayConfig('card_shop')
    epayGatewayApiMock.get.mockImplementation((provider: PaymentGatewayProvider) =>
      Promise.resolve(provider === 'card_shop' ? savedConfig : gatewayConfig(provider))
    )
    epayGatewayApiMock.update.mockReturnValue(pendingSave.promise)

    const { root } = mountSettings()
    await flushPromises()
    const shopTab = root.querySelector<HTMLButtonElement>('[data-testid="payment-provider-tab-card_shop"]')!
    const epayTab = root.querySelector<HTMLButtonElement>('[data-testid="payment-provider-tab-epay"]')!
    shopTab.click()
    await flushPromises()

    const urlInput = root.querySelector<HTMLInputElement>('#card-shop-url')!
    urlInput.value = newUrl
    urlInput.dispatchEvent(new Event('input', { bubbles: true }))
    await nextTick()
    root.querySelector<HTMLButtonElement>('[data-testid="payment-gateway-save-button"]')!.click()
    await nextTick()

    epayTab.click()
    shopTab.click()
    await flushPromises()
    expect(epayGatewayApiMock.get.mock.calls).toEqual([['epay'], ['card_shop']])
    expect(epayTab.disabled).toBe(true)
    expect(root.querySelector<HTMLInputElement>('#card-shop-url')!.value).toBe(newUrl)
    expect(epayGatewayApiMock.update).toHaveBeenCalledOnce()

    savedConfig = gatewayConfig('card_shop', { endpoint_url: newUrl })
    pendingSave.resolve(savedConfig)
    await flushPromises()
    expect(epayTab.disabled).toBe(false)
    epayTab.click()
    await flushPromises()
    shopTab.click()
    await flushPromises()
    expect(root.querySelector<HTMLInputElement>('#card-shop-url')!.value).toBe(newUrl)
  })

  it('ignores out-of-order epay response after card_shop has loaded and saves card_shop url intact', async () => {
    const epayDeferred = deferred<EpayGatewayConfig>()
    const cardShopDeferred = deferred<EpayGatewayConfig>()

    epayGatewayApiMock.get.mockImplementation((provider: PaymentGatewayProvider) => {
      if (provider === 'epay') return epayDeferred.promise
      if (provider === 'card_shop') return cardShopDeferred.promise
      return Promise.resolve(gatewayConfig(provider))
    })
    epayGatewayApiMock.update.mockResolvedValue(gatewayConfig('card_shop'))

    const { root } = mountSettings()
    await flushPromises()

    // Switch to card_shop before epay finishes
    root.querySelector<HTMLButtonElement>('[data-testid="payment-provider-tab-card_shop"]')!.click()
    await flushPromises()

    // card_shop resolves first
    cardShopDeferred.resolve(gatewayConfig('card_shop', {
      endpoint_url: 'https://shop.example.com/cards',
    }))
    await flushPromises()

    // Stale epay response arrives later with epay's API URL
    epayDeferred.resolve(gatewayConfig('epay', {
      endpoint_url: 'https://epay.example.com/submit.php',
    }))
    await flushPromises()

    const urlInput = root.querySelector<HTMLInputElement>('#card-shop-url')!
    expect(urlInput.value).toBe('https://shop.example.com/cards')

    const saveButton = root.querySelector<HTMLButtonElement>('[data-testid="payment-gateway-save-button"]')!
    expect(saveButton.disabled).toBe(false)
    saveButton.click()
    await flushPromises()

    expect(epayGatewayApiMock.update).toHaveBeenCalledTimes(1)
    expect(epayGatewayApiMock.update).toHaveBeenCalledWith(
      expect.objectContaining({ endpoint_url: 'https://shop.example.com/cards' }),
      'card_shop'
    )
  })

  it('clears previous provider data and disables saving when switching to card_shop fails to load', async () => {
    epayGatewayApiMock.get.mockImplementation((provider: PaymentGatewayProvider) => {
      if (provider === 'epay') {
        return Promise.resolve(gatewayConfig('epay', {
          endpoint_url: 'https://epay.example.com/submit.php',
        }))
      }
      if (provider === 'card_shop') {
        return Promise.reject(new Error('network error'))
      }
      return Promise.resolve(gatewayConfig(provider))
    })

    const { root } = mountSettings()
    await flushPromises()

    // Switch to card_shop whose load fails
    root.querySelector<HTMLButtonElement>('[data-testid="payment-provider-tab-card_shop"]')!.click()
    await flushPromises()

    expect(root.querySelector('[data-testid="payment-gateway-load-error"]')).not.toBeNull()
    expect(root.querySelector('#card-shop-url')).toBeNull()

    const saveButton = root.querySelector<HTMLButtonElement>('[data-testid="payment-gateway-save-button"]')!
    const testButton = root.querySelector<HTMLButtonElement>('[data-testid="payment-gateway-test-button"]')!
    expect(saveButton.disabled).toBe(true)
    expect(testButton.disabled).toBe(true)

    saveButton.click()
    await flushPromises()
    expect(epayGatewayApiMock.update).not.toHaveBeenCalled()

    // Retrying after backend recovers loads card_shop and re-enables saving
    epayGatewayApiMock.get.mockResolvedValueOnce(gatewayConfig('card_shop', {
      endpoint_url: 'https://recovered-shop.example.com',
    }))
    root.querySelector<HTMLButtonElement>('[data-testid="payment-gateway-load-error"] button')!.click()
    await flushPromises()

    expect(root.querySelector('[data-testid="payment-gateway-load-error"]')).toBeNull()
    expect(root.querySelector<HTMLInputElement>('#card-shop-url')!.value).toBe('https://recovered-shop.example.com')
    expect(saveButton.disabled).toBe(false)
  })
})
