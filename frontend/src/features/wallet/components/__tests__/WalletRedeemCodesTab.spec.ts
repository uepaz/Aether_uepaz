import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createApp, nextTick, type App } from 'vue'
import type { RedeemCodeBatch } from '@/api/admin-payments'
import WalletRedeemCodesTab from '../WalletRedeemCodesTab.vue'

const adminPaymentsApiMock = vi.hoisted(() => ({
  listRedeemCodeBatches: vi.fn(),
  createRedeemCodeBatch: vi.fn(),
  listRedeemCodes: vi.fn(),
  updateRedeemCodeBatchBalanceBucket: vi.fn(),
  appendRedeemCodes: vi.fn(),
  updateRedeemCodeBatch: vi.fn(),
  disableRedeemCodeBatch: vi.fn(),
  deleteRedeemCodeBatch: vi.fn(),
  disableRedeemCode: vi.fn(),
}))
const toastMock = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))
const clipboardMock = vi.hoisted(() => ({ copyToClipboard: vi.fn() }))
const confirmMock = vi.hoisted(() => ({ confirmDanger: vi.fn(), confirmWarning: vi.fn() }))

vi.mock('@/api/admin-payments', () => ({ adminPaymentsApi: adminPaymentsApiMock }))
vi.mock('@/composables/useToast', () => ({ useToast: () => toastMock }))
vi.mock('@/composables/useClipboard', () => ({ useClipboard: () => clipboardMock }))
vi.mock('@/composables/useConfirm', () => ({ useConfirm: () => confirmMock }))
vi.mock('@/utils/logger', () => ({ log: { error: vi.fn() } }))
vi.mock('@/components/ui', async () => {
  const { defineComponent, h } = await import('vue')
  const passthrough = defineComponent({
    inheritAttrs: false,
    setup: (_, { attrs, slots }) => () => h('div', attrs, slots.default?.()),
  })
  const tableEl = (tag: string) => defineComponent({
    inheritAttrs: false,
    setup: (_, { attrs, slots }) => () => h(tag, attrs, slots.default?.()),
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
  const dialog = defineComponent({
    inheritAttrs: false,
    props: { open: Boolean, zIndex: Number },
    emits: ['update:open'],
    setup: (props, { attrs, slots }) => () => (
      props.open
        ? h('div', { ...attrs, 'data-dialog': 'open', 'data-z-index': props.zIndex ?? 60 }, [
          slots.header?.(),
          slots.default?.(),
          slots.footer?.(),
        ])
        : null
    ),
  })
  return {
    Badge: passthrough,
    Button: button,
    Dialog: dialog,
    Input: input,
    Label: tableEl('label'),
    Pagination: passthrough,
    RefreshButton: button,
    Switch: switchComp,
    Table: tableEl('table'),
    TableBody: tableEl('tbody'),
    TableCell: tableEl('td'),
    TableHead: tableEl('th'),
    TableHeader: tableEl('thead'),
    TableRow: tableEl('tr'),
  }
})
vi.mock('@/components/common', async () => {
  const { defineComponent, h } = await import('vue')
  return {
    EmptyState: defineComponent({ setup: () => () => h('div') }),
  }
})

const mountedApps: Array<{ app: App; root: HTMLElement }> = []

function makeBatch(overrides: Partial<RedeemCodeBatch> = {}): RedeemCodeBatch {
  return {
    id: 'batch-1',
    name: '20元批次',
    amount_usd: 20,
    currency: 'USD',
    balance_bucket: 'gift',
    total_count: 2,
    redeemed_count: 0,
    active_count: 2,
    status: 'active',
    description: null,
    created_by: 'admin-1',
    expires_at: null,
    created_at: '2026-12-07T00:00:00Z',
    updated_at: '2026-12-07T00:00:00Z',
    ...overrides,
  }
}

async function flushPromises() {
  for (let i = 0; i < 10; i += 1) await Promise.resolve()
  await nextTick()
}

async function mountTab() {
  const root = document.createElement('div')
  document.body.append(root)
  const app = createApp(WalletRedeemCodesTab)
  const vm = app.mount(root) as unknown as { load: () => Promise<void> }
  mountedApps.push({ app, root })
  await vm.load()
  await flushPromises()
  return { app, root, vm }
}

beforeEach(() => {
  vi.resetAllMocks()
  clipboardMock.copyToClipboard.mockResolvedValue(true)
  adminPaymentsApiMock.listRedeemCodeBatches.mockResolvedValue({
    items: [makeBatch({ id: 'batch-old', name: '历史批次', balance_bucket: 'gift' })],
    total: 1,
    limit: 20,
    offset: 0,
  })
  adminPaymentsApiMock.listRedeemCodes.mockResolvedValue({
    batch: makeBatch(),
    items: [],
    total: 0,
    limit: 20,
    offset: 0,
  })
})

afterEach(() => {
  for (const { app, root } of mountedApps.splice(0)) {
    app.unmount()
    root.remove()
  }
  vi.restoreAllMocks()
})

describe('WalletRedeemCodesTab redesigned table, create modal, and detail drawer', () => {
  it('switches an existing batch between gift and recharge balance buckets', async () => {
    adminPaymentsApiMock.updateRedeemCodeBatchBalanceBucket.mockResolvedValueOnce({
      batch: makeBatch({ id: 'batch-old', name: '历史批次', balance_bucket: 'recharge' }),
    })

    const { root } = await mountTab()
    const rechargeBtn = root.querySelector<HTMLButtonElement>('[data-testid="batch-bucket-recharge-batch-old"]')!
    const oldCopyBtn = root.querySelector<HTMLButtonElement>('[data-testid="batch-copy-codes-batch-old"]')!
    expect(oldCopyBtn.disabled).toBe(true)

    rechargeBtn.click()
    await flushPromises()

    expect(adminPaymentsApiMock.updateRedeemCodeBatchBalanceBucket).toHaveBeenCalledWith('batch-old', 'recharge')
    expect(rechargeBtn.getAttribute('aria-checked')).toBe('true')
  })

  it('creates a batch in the dialog, opens the detail drawer without a latest-batch banner, and copies codes one per line', async () => {
    const createdBatch = makeBatch({ id: 'batch-new', name: '卡网20', balance_bucket: 'gift' })
    adminPaymentsApiMock.createRedeemCodeBatch.mockResolvedValueOnce({
      batch: createdBatch,
      codes: [
        { id: 'c1', code: 'AAAA-BBBB-CCCC-1111', masked_code: 'AAAA-****-1111' },
        { id: 'c2', code: 'DDDD-EEEE-FFFF-2222', masked_code: 'DDDD-****-2222' },
      ],
    })
    adminPaymentsApiMock.listRedeemCodeBatches
      .mockResolvedValueOnce({ items: [], total: 0, limit: 20, offset: 0 })
      .mockResolvedValueOnce({ items: [createdBatch], total: 1, limit: 20, offset: 0 })
    adminPaymentsApiMock.listRedeemCodes.mockResolvedValueOnce({
      batch: createdBatch,
      items: [
        { id: 'c1', batch_id: 'batch-new', code_prefix: 'AAAA', code_suffix: '1111', masked_code: 'AAAA-****-1111', status: 'active', created_at: null, updated_at: null },
        { id: 'c2', batch_id: 'batch-new', code_prefix: 'DDDD', code_suffix: '2222', masked_code: 'DDDD-****-2222', status: 'active', created_at: null, updated_at: null },
      ],
      total: 2,
      limit: 20,
      offset: 0,
    })

    const { root } = await mountTab()

    // Open create modal
    root.querySelector<HTMLButtonElement>('[data-testid="open-create-redeem-dialog"]')!.click()
    await flushPromises()

    // Select gift bucket in dialog and fill batch name
    root.querySelector<HTMLButtonElement>('[data-testid="redeem-form-bucket-gift"]')!.click()
    const nameInput = root.querySelector<HTMLInputElement>('#redeem-batch-name')!
    nameInput.value = '卡网20'
    nameInput.dispatchEvent(new Event('input'))
    await flushPromises()

    root.querySelector<HTMLButtonElement>('[data-testid="redeem-generate-button"]')!.click()
    await flushPromises()

    expect(adminPaymentsApiMock.createRedeemCodeBatch).toHaveBeenCalledWith(
      expect.objectContaining({
        name: '卡网20',
        balance_bucket: 'gift',
      })
    )

    // No redundant latest-generated banner
    expect(root.querySelector('[data-testid="redeem-latest-copy-button"]')).toBeNull()

    // Copy from batch row copies all plaintext codes one per line
    const rowCopyBtn = root.querySelector<HTMLButtonElement>('[data-testid="batch-copy-codes-batch-new"]')!
    expect(rowCopyBtn.disabled).toBe(false)
    rowCopyBtn.click()
    await flushPromises()

    expect(clipboardMock.copyToClipboard).toHaveBeenCalledWith(
      'AAAA-BBBB-CCCC-1111\nDDDD-EEEE-FFFF-2222',
      false
    )

    // Detail drawer also opened automatically with copy-all action
    const drawerCopyBtn = root.querySelector<HTMLButtonElement>('[data-testid="detail-copy-all-codes"]')!
    expect(drawerCopyBtn).not.toBeNull()
  })

  it('clears previous codes immediately and ignores stale drawer responses when switching batches', async () => {
    const batchA = makeBatch({ id: 'batch-a', name: '批次A', balance_bucket: 'gift' })
    const batchB = makeBatch({ id: 'batch-b', name: '批次B', balance_bucket: 'recharge' })
    adminPaymentsApiMock.listRedeemCodeBatches.mockResolvedValueOnce({
      items: [batchA, batchB],
      total: 2,
      limit: 20,
      offset: 0,
    })

    let resolveA!: (value: unknown) => void
    let resolveB!: (value: unknown) => void
    const pendingA = new Promise(resolve => { resolveA = resolve })
    const pendingB = new Promise(resolve => { resolveB = resolve })

    adminPaymentsApiMock.listRedeemCodes
      .mockResolvedValueOnce({
        batch: batchA,
        items: [
          { id: 'code-a1', batch_id: 'batch-a', code_prefix: 'AAAA', code_suffix: '1111', masked_code: 'AAAA-****-1111', status: 'active', created_at: null, updated_at: null },
        ],
        total: 1,
        limit: 20,
        offset: 0,
      })
      .mockImplementationOnce(() => pendingB)
      .mockImplementationOnce(() => pendingA)

    const { root } = await mountTab()

    // Open batch A first and wait for its codes to render
    root.querySelector<HTMLButtonElement>('[data-testid="batch-view-codes-batch-a"]')!.click()
    await flushPromises()
    expect(root.textContent).toContain('AAAA-****-1111')

    // Switch to batch B while B is still loading: A's codes must be cleared immediately
    root.querySelector<HTMLButtonElement>('[data-testid="batch-view-codes-batch-b"]')!.click()
    await flushPromises()
    expect(root.textContent).toContain('批次B')
    expect(root.textContent).not.toContain('AAAA-****-1111')
    expect(root.querySelector('[data-testid="redeem-codes-loading"]')).not.toBeNull()

    // Now switch back to A (starts pendingA), then back to B? Even simpler: resolve B after checking cleared state
    resolveB({
      batch: batchB,
      items: [
        { id: 'code-b1', batch_id: 'batch-b', code_prefix: 'BBBB', code_suffix: '2222', masked_code: 'BBBB-****-2222', status: 'active', created_at: null, updated_at: null },
      ],
      total: 1,
      limit: 20,
      offset: 0,
    })
    await flushPromises()
    expect(root.textContent).toContain('BBBB-****-2222')
    expect(root.textContent).not.toContain('AAAA-****-1111')

    // Start loading A (pendingA), then immediately switch to B (resolves immediately)
    adminPaymentsApiMock.listRedeemCodes.mockResolvedValueOnce({
      batch: batchB,
      items: [
        { id: 'code-b2', batch_id: 'batch-b', code_prefix: 'BBBB', code_suffix: '3333', masked_code: 'BBBB-****-3333', status: 'active', created_at: null, updated_at: null },
      ],
      total: 1,
      limit: 20,
      offset: 0,
    })
    root.querySelector<HTMLButtonElement>('[data-testid="batch-view-codes-batch-a"]')!.click()
    await flushPromises()
    root.querySelector<HTMLButtonElement>('[data-testid="batch-view-codes-batch-b"]')!.click()
    await flushPromises()
    expect(root.textContent).toContain('BBBB-****-3333')

    // Late response from A must be ignored and not overwrite B's codes
    resolveA({
      batch: batchA,
      items: [
        { id: 'code-a-stale', batch_id: 'batch-a', code_prefix: 'STAL', code_suffix: '9999', masked_code: 'STAL-****-9999', status: 'active', created_at: null, updated_at: null },
      ],
      total: 1,
      limit: 20,
      offset: 0,
    })
    await flushPromises()
    expect(root.textContent).toContain('BBBB-****-3333')
    expect(root.textContent).not.toContain('STAL-****-9999')
  })

  it('keeps per-batch bucket locks independent and prevents stale list responses from reverting saved bucket', async () => {
    const batchA = makeBatch({ id: 'batch-a', name: '批次A', balance_bucket: 'gift' })
    const batchB = makeBatch({ id: 'batch-b', name: '批次B', balance_bucket: 'gift' })
    adminPaymentsApiMock.listRedeemCodeBatches.mockResolvedValueOnce({
      items: [batchA, batchB],
      total: 2,
      limit: 20,
      offset: 0,
    })

    let resolveBucketA!: (value: unknown) => void
    let resolveBucketB!: (value: unknown) => void
    let resolveStaleList!: (value: unknown) => void
    adminPaymentsApiMock.updateRedeemCodeBatchBalanceBucket
      .mockImplementationOnce(() => new Promise(resolve => { resolveBucketA = resolve }))
      .mockImplementationOnce(() => new Promise(resolve => { resolveBucketB = resolve }))

    const { root, vm } = await mountTab()

    // Start a refresh that will resolve late with stale 'gift' bucket for batchA
    adminPaymentsApiMock.listRedeemCodeBatches.mockImplementationOnce(
      () => new Promise(resolve => { resolveStaleList = resolve })
    )
    const staleRefreshPromise = vm.load()

    const rechargeBtnA = root.querySelector<HTMLButtonElement>('[data-testid="batch-bucket-recharge-batch-a"]')!
    const rechargeBtnB = root.querySelector<HTMLButtonElement>('[data-testid="batch-bucket-recharge-batch-b"]')!

    // Click A then B before A finishes: BOTH must remain disabled independently
    rechargeBtnA.click()
    await flushPromises()
    expect(rechargeBtnA.disabled).toBe(true)

    rechargeBtnB.click()
    await flushPromises()
    expect(rechargeBtnA.disabled).toBe(true)
    expect(rechargeBtnB.disabled).toBe(true)

    // Resolve A and B
    resolveBucketA({ batch: makeBatch({ id: 'batch-a', name: '批次A', balance_bucket: 'recharge' }) })
    await flushPromises()
    expect(rechargeBtnA.disabled).toBe(false)
    expect(rechargeBtnA.getAttribute('aria-checked')).toBe('true')
    expect(rechargeBtnB.disabled).toBe(true)

    resolveBucketB({ batch: makeBatch({ id: 'batch-b', name: '批次B', balance_bucket: 'recharge' }) })
    await flushPromises()
    expect(rechargeBtnB.disabled).toBe(false)
    expect(rechargeBtnB.getAttribute('aria-checked')).toBe('true')

    // Now let the earlier refresh resolve with stale 'gift' values: saved 'recharge' must NOT revert
    resolveStaleList({ items: [batchA, batchB], total: 2, limit: 20, offset: 0 })
    await staleRefreshPromise
    await flushPromises()

    expect(
      root.querySelector<HTMLButtonElement>('[data-testid="batch-bucket-recharge-batch-a"]')!.getAttribute('aria-checked')
    ).toBe('true')
    expect(
      root.querySelector<HTMLButtonElement>('[data-testid="batch-bucket-recharge-batch-b"]')!.getAttribute('aria-checked')
    ).toBe('true')
  })

  it('appends more redeem codes to an existing active batch and unlocks one-per-line copy', async () => {
    const existingBatch = makeBatch({
      id: 'batch-topup',
      name: '20元卡密',
      balance_bucket: 'recharge',
      total_count: 2,
      active_count: 1,
      redeemed_count: 1,
    })
    const expiredBatch = makeBatch({
      id: 'batch-expired',
      name: '过期批次',
      expires_at: '2020-01-01T00:00:00Z',
    })
    const updatedBatch = makeBatch({
      id: 'batch-topup',
      name: '20元卡密',
      balance_bucket: 'recharge',
      total_count: 5,
      active_count: 4,
      redeemed_count: 1,
    })

    adminPaymentsApiMock.listRedeemCodeBatches
      .mockResolvedValueOnce({ items: [existingBatch, expiredBatch], total: 2, limit: 20, offset: 0 })
      .mockResolvedValueOnce({ items: [updatedBatch, expiredBatch], total: 2, limit: 20, offset: 0 })
    adminPaymentsApiMock.appendRedeemCodes.mockResolvedValueOnce({
      batch: updatedBatch,
      codes: [
        { id: 'c-new-1', code: 'NEW1-AAAA-BBBB-1111', masked_code: 'NEW1-****-1111' },
        { id: 'c-new-2', code: 'NEW2-CCCC-DDDD-2222', masked_code: 'NEW2-****-2222' },
        { id: 'c-new-3', code: 'NEW3-EEEE-FFFF-3333', masked_code: 'NEW3-****-3333' },
      ],
    })
    adminPaymentsApiMock.listRedeemCodes.mockResolvedValueOnce({
      batch: updatedBatch,
      items: [
        { id: 'c-new-1', batch_id: 'batch-topup', code_prefix: 'NEW1', code_suffix: '1111', masked_code: 'NEW1-****-1111', status: 'active', created_at: null, updated_at: null },
        { id: 'c-new-2', batch_id: 'batch-topup', code_prefix: 'NEW2', code_suffix: '2222', masked_code: 'NEW2-****-2222', status: 'active', created_at: null, updated_at: null },
        { id: 'c-new-3', batch_id: 'batch-topup', code_prefix: 'NEW3', code_suffix: '3333', masked_code: 'NEW3-****-3333', status: 'active', created_at: null, updated_at: null },
      ],
      total: 5,
      limit: 20,
      offset: 0,
    })

    const { root } = await mountTab()

    // Expired batch append button is disabled
    const expiredAppendBtn = root.querySelector<HTMLButtonElement>('[data-testid="batch-append-codes-batch-expired"]')!
    expect(expiredAppendBtn.disabled).toBe(true)

    // Open append dialog on active batch and set count = 3
    const appendBtn = root.querySelector<HTMLButtonElement>('[data-testid="batch-append-codes-batch-topup"]')!
    expect(appendBtn.disabled).toBe(false)
    appendBtn.click()
    await flushPromises()

    const countInput = root.querySelector<HTMLInputElement>('#redeem-append-count')!
    countInput.value = '3'
    countInput.dispatchEvent(new Event('input'))
    await flushPromises()

    root.querySelector<HTMLButtonElement>('[data-testid="redeem-append-confirm-button"]')!.click()
    await flushPromises()

    expect(adminPaymentsApiMock.appendRedeemCodes).toHaveBeenCalledWith(
      'batch-topup',
      3,
      expect.any(String)
    )

    // Row copy button is now unlocked and copies the 3 newly appended codes one per line
    const rowCopyBtn = root.querySelector<HTMLButtonElement>('[data-testid="batch-copy-codes-batch-topup"]')!
    expect(rowCopyBtn.disabled).toBe(false)
    expect(rowCopyBtn.textContent).toContain('复制新增 (3)')
    rowCopyBtn.click()
    await flushPromises()

    expect(clipboardMock.copyToClipboard).toHaveBeenCalledWith(
      'NEW1-AAAA-BBBB-1111\nNEW2-CCCC-DDDD-2222\nNEW3-EEEE-FFFF-3333',
      false
    )

    // Append 2 more codes in the same session: row copy and drawer primary copy must copy ONLY the latest 2 appended codes
    const updatedBatch2 = makeBatch({
      id: 'batch-topup',
      name: '20元卡密',
      balance_bucket: 'recharge',
      total_count: 7,
      active_count: 6,
      redeemed_count: 1,
    })
    adminPaymentsApiMock.listRedeemCodeBatches.mockResolvedValueOnce({
      items: [updatedBatch2, expiredBatch],
      total: 2,
      limit: 20,
      offset: 0,
    })
    adminPaymentsApiMock.appendRedeemCodes.mockResolvedValueOnce({
      batch: updatedBatch2,
      codes: [
        { id: 'c-new-4', code: 'NEW4-GGGG-HHHH-4444', masked_code: 'NEW4-****-4444' },
        { id: 'c-new-5', code: 'NEW5-IIII-JJJJ-5555', masked_code: 'NEW5-****-5555' },
      ],
    })
    adminPaymentsApiMock.listRedeemCodes.mockResolvedValueOnce({
      batch: updatedBatch2,
      items: [
        { id: 'c-new-4', batch_id: 'batch-topup', code_prefix: 'NEW4', code_suffix: '4444', masked_code: 'NEW4-****-4444', status: 'active', created_at: null, updated_at: null },
        { id: 'c-new-5', batch_id: 'batch-topup', code_prefix: 'NEW5', code_suffix: '5555', masked_code: 'NEW5-****-5555', status: 'active', created_at: null, updated_at: null },
      ],
      total: 7,
      limit: 20,
      offset: 0,
    })

    root.querySelector<HTMLButtonElement>('[data-testid="detail-append-codes"]')!.click()
    await flushPromises()
    const countInput2 = root.querySelector<HTMLInputElement>('#redeem-append-count')!
    countInput2.value = '2'
    countInput2.dispatchEvent(new Event('input'))
    await flushPromises()
    root.querySelector<HTMLButtonElement>('[data-testid="redeem-append-confirm-button"]')!.click()
    await flushPromises()

    // Primary button in drawer copies ONLY the 2 newly appended codes
    const drawerLatestCopyBtn = root.querySelector<HTMLButtonElement>('[data-testid="detail-copy-latest-appended"]')!
    expect(drawerLatestCopyBtn.textContent).toContain('复制本次新增 (2)')
    drawerLatestCopyBtn.click()
    await flushPromises()
    expect(clipboardMock.copyToClipboard).toHaveBeenLastCalledWith(
      'NEW4-GGGG-HHHH-4444\nNEW5-IIII-JJJJ-5555',
      false
    )

    // Row copy button also copies ONLY the 2 newly appended codes (no duplicates from earlier batch)
    const rowCopyBtn2 = root.querySelector<HTMLButtonElement>('[data-testid="batch-copy-codes-batch-topup"]')!
    expect(rowCopyBtn2.textContent).toContain('复制新增 (2)')
    rowCopyBtn2.click()
    await flushPromises()
    expect(clipboardMock.copyToClipboard).toHaveBeenLastCalledWith(
      'NEW4-GGGG-HHHH-4444\nNEW5-IIII-JJJJ-5555',
      false
    )

    // Secondary button in drawer still allows copying all 5 session plaintext codes
    const drawerAllCopyBtn = root.querySelector<HTMLButtonElement>('[data-testid="detail-copy-all-codes"]')!
    expect(drawerAllCopyBtn.textContent).toContain('复制会话全部 (5)')
    drawerAllCopyBtn.click()
    await flushPromises()
    expect(clipboardMock.copyToClipboard).toHaveBeenLastCalledWith(
      'NEW4-GGGG-HHHH-4444\nNEW5-IIII-JJJJ-5555\nNEW1-AAAA-BBBB-1111\nNEW2-CCCC-DDDD-2222\nNEW3-EEEE-FFFF-3333',
      false
    )
  })

  it('renders append dialog above the detail drawer and does not hijack drawer after switching batches', async () => {
    const batchA = makeBatch({ id: 'batch-a', name: '批次A', balance_bucket: 'recharge' })
    const batchB = makeBatch({ id: 'batch-b', name: '批次B', balance_bucket: 'gift' })
    adminPaymentsApiMock.listRedeemCodeBatches
      .mockResolvedValueOnce({ items: [batchA, batchB], total: 2, limit: 20, offset: 0 })
      .mockResolvedValueOnce({ items: [{ ...batchA, total_count: 5, active_count: 5 }, batchB], total: 2, limit: 20, offset: 0 })

    let resolveAppendA!: (value: unknown) => void
    adminPaymentsApiMock.appendRedeemCodes.mockImplementationOnce(
      () => new Promise(resolve => { resolveAppendA = resolve })
    )
    adminPaymentsApiMock.listRedeemCodes
      .mockResolvedValueOnce({ batch: batchA, items: [], total: 0, limit: 20, offset: 0 })
      .mockResolvedValueOnce({
        batch: batchB,
        items: [
          { id: 'code-b1', batch_id: 'batch-b', code_prefix: 'BBBB', code_suffix: '2222', masked_code: 'BBBB-****-2222', status: 'active', created_at: null, updated_at: null },
        ],
        total: 1,
        limit: 20,
        offset: 0,
      })

    const { root } = await mountTab()

    // Open A's drawer then open append dialog: append dialog must have higher z-index than drawer
    root.querySelector<HTMLButtonElement>('[data-testid="batch-view-codes-batch-a"]')!.click()
    await flushPromises()
    root.querySelector<HTMLButtonElement>('[data-testid="detail-append-codes"]')!.click()
    await flushPromises()

    const appendDialog = root.querySelector<HTMLElement>('[data-testid="redeem-append-dialog"]')!
    expect(Number(appendDialog.dataset.zIndex)).toBeGreaterThan(60)

    // Submit append for A, then close append dialog and switch drawer to B before A resolves
    root.querySelector<HTMLButtonElement>('[data-testid="redeem-append-confirm-button"]')!.click()
    await flushPromises()
    // Simulate closing append dialog and navigating to batch B
    root.querySelector<HTMLButtonElement>('[data-testid="batch-view-codes-batch-b"]')!.click()
    await flushPromises()
    expect(root.textContent).toContain('BBBB-****-2222')

    resolveAppendA({
      batch: { ...batchA, total_count: 5, active_count: 5 },
      codes: [{ id: 'a-new-1', code: 'AAAA-NEW1-1111-2222', masked_code: 'AAAA-****-2222' }],
    })
    await flushPromises()

    // Drawer must stay on B and NOT jump back to A, while A's row copy is unlocked with the new code
    expect(root.textContent).toContain('BBBB-****-2222')
    const rowCopyA = root.querySelector<HTMLButtonElement>('[data-testid="batch-copy-codes-batch-a"]')!
    expect(rowCopyA.disabled).toBe(false)
    expect(rowCopyA.textContent).toContain('复制新增 (1)')
  })

  it('updates drawer state when disabling a batch filtered out of the active batch list', async () => {
    const activeBatch = makeBatch({ id: 'batch-active', name: '可用批次', status: 'active', active_count: 2 })
    const disabledBatch = makeBatch({ id: 'batch-active', name: '可用批次', status: 'disabled', active_count: 0 })

    adminPaymentsApiMock.listRedeemCodeBatches
      .mockResolvedValueOnce({ items: [activeBatch], total: 1, limit: 20, offset: 0 })
      // After disabling under active filter, list no longer contains the batch
      .mockResolvedValueOnce({ items: [], total: 0, limit: 20, offset: 0 })
    adminPaymentsApiMock.listRedeemCodes
      .mockResolvedValueOnce({ batch: activeBatch, items: [], total: 0, limit: 20, offset: 0 })
      .mockResolvedValueOnce({ batch: disabledBatch, items: [], total: 0, limit: 20, offset: 0 })
    adminPaymentsApiMock.disableRedeemCodeBatch.mockResolvedValueOnce({ batch: disabledBatch })

    const { root } = await mountTab()

    root.querySelector<HTMLButtonElement>('[data-testid="batch-view-codes-batch-active"]')!.click()
    await flushPromises()
    expect(root.querySelector('[data-testid="detail-append-codes"]')).not.toBeNull()

    root.querySelector<HTMLButtonElement>('[data-testid="batch-disable-batch-active"]')!.click()
    await flushPromises()

    // Drawer must reflect disabled status and hide the append button even though batch left the filtered list
    expect(root.querySelector('[data-testid="detail-append-codes"]')).toBeNull()
  })

  it('does not reopen closed detail drawer when batch refresh finishes after append', async () => {
    const batchA = makeBatch({ id: 'batch-a', name: '批次A', balance_bucket: 'recharge' })
    let resolveListRefresh!: (value: unknown) => void
    adminPaymentsApiMock.listRedeemCodeBatches
      .mockResolvedValueOnce({ items: [batchA], total: 1, limit: 20, offset: 0 })
      .mockImplementationOnce(() => new Promise(resolve => { resolveListRefresh = resolve }))
    adminPaymentsApiMock.listRedeemCodes.mockResolvedValueOnce({
      batch: batchA,
      items: [],
      total: 0,
      limit: 20,
      offset: 0,
    })
    adminPaymentsApiMock.appendRedeemCodes.mockResolvedValueOnce({
      batch: { ...batchA, total_count: 5, active_count: 5 },
      codes: [{ id: 'a-new-1', code: 'AAAA-NEW1-1111-2222', masked_code: 'AAAA-****-2222' }],
    })

    const { root } = await mountTab()

    // Open drawer for A, then open append dialog and confirm
    root.querySelector<HTMLButtonElement>('[data-testid="batch-view-codes-batch-a"]')!.click()
    await flushPromises()
    root.querySelector<HTMLButtonElement>('[data-testid="detail-append-codes"]')!.click()
    await flushPromises()
    root.querySelector<HTMLButtonElement>('[data-testid="redeem-append-confirm-button"]')!.click()
    await flushPromises()

    // While list refresh is still pending, close the detail drawer
    const closeDrawerBtn = root.querySelector<HTMLButtonElement>('button[aria-label="关闭"]')!
    closeDrawerBtn.click()
    await flushPromises()
    expect(root.querySelector('button[aria-label="关闭"]')).toBeNull()

    // Now finish list refresh: closed drawer must NOT reopen
    resolveListRefresh({
      items: [{ ...batchA, total_count: 5, active_count: 5 }],
      total: 1,
      limit: 20,
      offset: 0,
    })
    await flushPromises()

    expect(root.querySelector('button[aria-label="关闭"]')).toBeNull()
  })

  it('blocks duplicate Enter submits, reuses request_id on retry, restores trigger focus, and keeps disabled state over stale list responses', async () => {
    const batchA = makeBatch({ id: 'batch-a', name: '批次A', status: 'active', active_count: 2 })
    const disabledA = makeBatch({ id: 'batch-a', name: '批次A', status: 'disabled', active_count: 0 })

    let resolveAppend!: (value: unknown) => void
    let resolveStaleList!: (value: unknown) => void
    adminPaymentsApiMock.listRedeemCodeBatches
      .mockResolvedValueOnce({ items: [batchA], total: 1, limit: 20, offset: 0 })
      .mockImplementationOnce(() => new Promise(resolve => { resolveStaleList = resolve }))
      .mockResolvedValueOnce({ items: [disabledA], total: 1, limit: 20, offset: 0 })
    adminPaymentsApiMock.listRedeemCodes
      .mockResolvedValueOnce({ batch: batchA, items: [], total: 0, limit: 20, offset: 0 })
      .mockRejectedValueOnce(new Error('network error'))
      .mockRejectedValueOnce(new Error('network error'))
    adminPaymentsApiMock.disableRedeemCodeBatch.mockResolvedValueOnce({ batch: disabledA })

    const { root, vm } = await mountTab()

    // 1. Duplicate Enter submits while request is in-flight only call appendRedeemCodes once
    const appendBtn = root.querySelector<HTMLButtonElement>('[data-testid="batch-append-codes-batch-a"]')!
    appendBtn.focus()
    appendBtn.click()
    await flushPromises()

    adminPaymentsApiMock.appendRedeemCodes.mockImplementationOnce(
      () => new Promise(resolve => { resolveAppend = resolve })
    )
    const countInput = root.querySelector<HTMLInputElement>('#redeem-append-count')!
    countInput.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }))
    countInput.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }))
    await flushPromises()
    expect(adminPaymentsApiMock.appendRedeemCodes).toHaveBeenCalledTimes(1)
    const firstRequestId = adminPaymentsApiMock.appendRedeemCodes.mock.calls[0][2]
    expect(typeof firstRequestId).toBe('string')

    // Reject first attempt, then retry: must reuse the exact same request_id
    resolveAppend(Promise.reject(new Error('timeout')))
    await flushPromises()
    adminPaymentsApiMock.appendRedeemCodes.mockRejectedValueOnce(new Error('still failing'))
    countInput.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }))
    await flushPromises()
    expect(adminPaymentsApiMock.appendRedeemCodes).toHaveBeenCalledTimes(2)
    expect(adminPaymentsApiMock.appendRedeemCodes.mock.calls[1][2]).toBe(firstRequestId)

    // Press Esc inside input: closes dialog and restores focus back to trigger button
    countInput.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }))
    await flushPromises()
    expect(root.querySelector('[data-testid="redeem-append-dialog"]')).toBeNull()
    expect(document.activeElement).toBe(appendBtn)

    // Reopen dialog for the same batch & count after failure: must STILL reuse the same request_id
    appendBtn.click()
    await flushPromises()
    adminPaymentsApiMock.appendRedeemCodes.mockRejectedValueOnce(new Error('still failing 2'))
    root.querySelector<HTMLInputElement>('#redeem-append-count')!
      .dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }))
    await flushPromises()
    expect(adminPaymentsApiMock.appendRedeemCodes).toHaveBeenCalledTimes(3)
    expect(adminPaymentsApiMock.appendRedeemCodes.mock.calls[2][2]).toBe(firstRequestId)
    root.querySelector<HTMLInputElement>('#redeem-append-count')!
      .dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }))
    await flushPromises()

    // 2. Confirmed disabled status must NOT revert when an earlier list query resolves late and detail reload fails
    root.querySelector<HTMLButtonElement>('[data-testid="batch-view-codes-batch-a"]')!.click()
    await flushPromises()
    expect(root.querySelector('[data-testid="detail-append-codes"]')).not.toBeNull()

    const staleListPromise = vm.load()
    root.querySelector<HTMLButtonElement>('[data-testid="batch-disable-batch-a"]')!.click()
    await flushPromises()
    expect(root.querySelector('[data-testid="detail-append-codes"]')).toBeNull()

    // Now the earlier list request resolves with stale status='active': drawer MUST stay disabled!
    resolveStaleList({ items: [batchA], total: 1, limit: 20, offset: 0 })
    await staleListPromise
    await flushPromises()
    expect(root.querySelector('[data-testid="detail-append-codes"]')).toBeNull()
  })

  it('supports double-click inline editing for batch name and amount with blur-cancel and amount confirmation', async () => {
    const activeBatch = makeBatch({
      id: 'batch-edit',
      name: '20',
      amount_usd: 20,
      total_count: 5,
      redeemed_count: 3,
      active_count: 2,
      status: 'active',
    })
    const disabledBatch = makeBatch({
      id: 'batch-disabled',
      name: '已停用批次',
      amount_usd: 50,
      status: 'disabled',
      active_count: 0,
    })

    let resolveStaleRefresh!: (value: unknown) => void
    adminPaymentsApiMock.listRedeemCodeBatches
      .mockResolvedValueOnce({ items: [activeBatch, disabledBatch], total: 2, limit: 20, offset: 0 })
      .mockImplementationOnce(() => new Promise(resolve => { resolveStaleRefresh = resolve }))
    adminPaymentsApiMock.updateRedeemCodeBatch
      .mockResolvedValueOnce({ batch: { ...activeBatch, name: '卡网20元' } })
      .mockResolvedValueOnce({ batch: { ...activeBatch, name: '卡网20元', amount_usd: 30 } })
    confirmMock.confirmWarning.mockResolvedValueOnce(false).mockResolvedValueOnce(true)

    const { root, vm } = await mountTab()

    // 1. Double-click name -> blur cancels without saving
    const nameCell = root.querySelector<HTMLElement>('[data-testid="batch-name-cell-batch-edit"]')!
    nameCell.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }))
    await flushPromises()
    const nameInput1 = root.querySelector<HTMLInputElement>('[data-testid="inline-edit-input"]')!
    nameInput1.value = '临时名字'
    nameInput1.dispatchEvent(new Event('input'))
    nameInput1.dispatchEvent(new FocusEvent('blur'))
    await flushPromises()
    expect(adminPaymentsApiMock.updateRedeemCodeBatch).not.toHaveBeenCalled()
    expect(root.querySelector('[data-testid="inline-edit-input"]')).toBeNull()

    // 2. Start a stale refresh, then double-click name and click check button to save
    const staleRefreshPromise = vm.load()
    root.querySelector<HTMLElement>('[data-testid="batch-name-cell-batch-edit"]')!
      .dispatchEvent(new MouseEvent('dblclick', { bubbles: true }))
    await flushPromises()
    const nameInput2 = root.querySelector<HTMLInputElement>('[data-testid="inline-edit-input"]')!
    nameInput2.value = '卡网20元'
    nameInput2.dispatchEvent(new Event('input'))
    root.querySelector<HTMLButtonElement>('[data-testid="inline-edit-confirm"]')!.click()
    await flushPromises()
    expect(adminPaymentsApiMock.updateRedeemCodeBatch).toHaveBeenCalledWith('batch-edit', { name: '卡网20元' })
    expect(root.querySelector('[data-testid="batch-name-cell-batch-edit"]')!.textContent?.trim()).toBe('卡网20元')

    // 3. Disabled batch cannot double-click amount
    root.querySelector<HTMLElement>('[data-testid="batch-amount-cell-batch-disabled"]')!
      .dispatchEvent(new MouseEvent('dblclick', { bubbles: true }))
    await flushPromises()
    expect(root.querySelector('[data-testid="inline-edit-input"]')).toBeNull()

    // 4. Double-click amount on active batch -> cancel confirm does not save
    root.querySelector<HTMLElement>('[data-testid="batch-amount-cell-batch-edit"]')!
      .dispatchEvent(new MouseEvent('dblclick', { bubbles: true }))
    await flushPromises()
    const amountInput1 = root.querySelector<HTMLInputElement>('[data-testid="inline-edit-input"]')!
    amountInput1.value = '30'
    amountInput1.dispatchEvent(new Event('input'))
    amountInput1.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }))
    await flushPromises()
    expect(confirmMock.confirmWarning).toHaveBeenCalledTimes(1)
    expect(adminPaymentsApiMock.updateRedeemCodeBatch).toHaveBeenCalledTimes(1)

    // 5. Double-click amount again -> confirm warning saves and survives stale list refresh
    root.querySelector<HTMLElement>('[data-testid="batch-amount-cell-batch-edit"]')!
      .dispatchEvent(new MouseEvent('dblclick', { bubbles: true }))
    await flushPromises()
    const amountInput2 = root.querySelector<HTMLInputElement>('[data-testid="inline-edit-input"]')!
    amountInput2.value = '30'
    amountInput2.dispatchEvent(new Event('input'))
    amountInput2.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }))
    await flushPromises()
    expect(confirmMock.confirmWarning).toHaveBeenCalledTimes(2)
    expect(adminPaymentsApiMock.updateRedeemCodeBatch).toHaveBeenLastCalledWith('batch-edit', { amount_usd: 30 })
    expect(root.querySelector('[data-testid="batch-amount-cell-batch-edit"]')!.textContent?.trim()).toBe('$30.00')

    // Stale refresh resolving late with old name '20' and amount 20 must NOT revert saved edits
    resolveStaleRefresh({ items: [activeBatch, disabledBatch], total: 2, limit: 20, offset: 0 })
    await staleRefreshPromise
    await flushPromises()
    expect(root.querySelector('[data-testid="batch-name-cell-batch-edit"]')!.textContent?.trim()).toBe('卡网20元')
    expect(root.querySelector('[data-testid="batch-amount-cell-batch-edit"]')!.textContent?.trim()).toBe('$30.00')
  })
})
