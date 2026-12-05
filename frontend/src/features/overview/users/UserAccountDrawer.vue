<template>
  <Dialog
    :model-value="true"
    :title="user.username"
    :description="drawerDescription"
    size="4xl"
    placement="right"
    @update:model-value="value => !value && $emit('close')"
  >
    <template #header-actions>
      <RouterLink
        :to="detailLink"
        class="inline-flex h-8 items-center gap-1.5 rounded-md border border-border/70 bg-background px-2.5 text-xs font-medium text-foreground transition-colors hover:bg-muted"
        @click="$emit('close')"
      >
        <span>{{ t('完整详情页', 'Full details') }}</span>
        <ExternalLink class="h-3.5 w-3.5 text-muted-foreground" />
      </RouterLink>
      <RefreshButton
        :loading="loading"
        :title="t('刷新', 'Refresh')"
        @click="refresh"
      />
      <Button
        ref="closeButton"
        variant="ghost"
        size="icon"
        :aria-label="t('关闭账目', 'Close account')"
        @click="$emit('close')"
      >
        <X class="h-4 w-4" />
      </Button>
    </template>

    <div
      class="space-y-5"
      data-user-account-drawer
    >
      <div
        class="flex flex-wrap items-center gap-1 rounded-xl border border-border/70 bg-muted/40 p-1"
        role="tablist"
        :aria-label="t('用户分析标签页', 'User analysis tabs')"
        data-user-drawer-tabs
      >
        <button
          v-for="tab in tabs"
          :key="tab.key"
          type="button"
          role="tab"
          :aria-selected="activeTab === tab.key"
          :data-drawer-tab="tab.key"
          class="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors sm:flex-none"
          :class="activeTab === tab.key
            ? 'bg-background text-foreground shadow-xs'
            : 'text-muted-foreground hover:text-foreground'"
          @click="selectTab(tab.key)"
        >
          <component
            :is="tab.icon"
            class="h-3.5 w-3.5"
          />
          <span>{{ tab.label }}</span>
        </button>
      </div>

      <section
        v-if="visitedTabs.has('overview')"
        v-show="activeTab === 'overview'"
        class="space-y-4"
        data-drawer-panel="overview"
      >
        <OverviewStatus
          :error="overviewError"
          @retry="refreshOverview"
        />
        <UserFinanceSummary
          :summary="overviewData?.data.summary"
          :finance="overviewData?.data.finance"
          detail
        />
        <UserReports
          :user-id="user.user_id"
          :revision="revision"
          hide-header
          hide-export
          compact
        />
      </section>

      <section
        v-if="visitedTabs.has('consumption')"
        v-show="activeTab === 'consumption'"
        class="space-y-3"
        data-drawer-panel="consumption"
      >
        <ConsumptionTable
          :user-id="user.user_id"
          :revision="revision"
        />
      </section>

      <section
        v-if="visitedTabs.has('wallet')"
        v-show="activeTab === 'wallet'"
        class="space-y-3"
        data-account-transactions
        data-drawer-panel="wallet"
      >
        <div class="flex items-center justify-between gap-2">
          <h2 class="text-sm font-semibold">
            {{ t('金额变动', 'Balance changes') }}
          </h2>
          <span class="rounded-full bg-blue-500/10 px-2 py-0.5 text-[11px] font-medium text-blue-600 dark:text-blue-400">
            {{ t('余额为当前实时值', 'Balances are current') }}
          </span>
        </div>
        <OverviewStatus
          :error="walletError || transactionsError"
          @retry="refreshWallet"
        />
        <dl
          v-if="wallet"
          class="grid grid-cols-1 gap-3 sm:grid-cols-3"
        >
          <div
            v-for="item in balances"
            :key="item.label"
            class="rounded-xl border bg-muted/30 p-3.5"
          >
            <dt class="text-xs text-muted-foreground">
              {{ item.label }}
            </dt>
            <dd class="mt-1 break-all text-lg font-semibold tabular-nums">
              {{ item.value }}
            </dd>
          </div>
        </dl>
        <template v-if="wallet || walletLoading || transactionsLoading">
          <WalletTransactionsTable
            v-if="!transactionsError || transactions"
            :items="transactions?.items || []"
            :loading="walletLoading || transactionsLoading"
            :timezone="timezone"
          />
          <Pagination
            v-if="transactions"
            :total="transactions.total"
            :current="Math.floor(offset / limit) + 1"
            :page-size="limit"
            :page-size-options="[25, 50, 100]"
            :aria-busy="transactionsLoading"
            @update:current="changePage"
            @update:page-size="resize"
          />
        </template>
        <p
          v-else-if="!walletError"
          class="py-8 text-center text-sm text-muted-foreground"
        >
          {{ t('该用户尚无钱包', 'This user has no wallet yet') }}
        </p>
      </section>

      <section
        v-if="visitedTabs.has('plans')"
        v-show="activeTab === 'plans'"
        class="space-y-3"
        data-account-plans
        data-drawer-panel="plans"
      >
        <h2 class="text-sm font-semibold">
          {{ t('套餐变动', 'Plan history') }}
        </h2>
        <OverviewStatus
          :error="plansError"
          @retry="refreshPlans"
        />
        <UserPlanList
          v-if="!plansError || plans"
          :entitlements="plans?.items || []"
          :loading="plansLoading"
          :timezone="timezone"
          show-updated-at
        />
      </section>
    </div>

    <template #footer>
      <Button
        variant="outline"
        @click="$emit('close')"
      >
        {{ t('关闭', 'Close') }}
      </Button>
    </template>
  </Dialog>
</template>

<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, reactive, ref, watch } from 'vue'
import { RouterLink } from 'vue-router'
import { ChartNoAxesCombined, ExternalLink, Layers, ReceiptText, Wallet, X } from 'lucide-vue-next'
import { Button, Dialog, Pagination, RefreshButton } from '@/components/ui'
import { adminWalletApi } from '@/api/admin-wallets'
import { overviewApi } from '@/api/overview'
import { usersApi } from '@/api/users'
import WalletTransactionsTable from '@/features/wallet/components/WalletTransactionsTable.vue'
import UserPlanList from '@/features/users/components/UserPlanList.vue'
import OverviewStatus from '../components/OverviewStatus.vue'
import UserFinanceSummary from './UserFinanceSummary.vue'
import UserReports from './UserReports.vue'
import ConsumptionTable from './ConsumptionTable.vue'
import { useOverviewQuery } from '../query'
import { useOverviewRequest } from '../useOverviewRequest'
import { useOverviewI18n } from '../i18n'
import { money } from '../format'

export type UserDrawerTab = 'overview' | 'consumption' | 'wallet' | 'plans'

const props = withDefaults(defineProps<{
  user: { user_id: string; username: string; email?: string | null; is_active?: boolean }
  timezone: string
  initialTab?: UserDrawerTab
}>(), {
  initialTab: 'overview',
})

defineEmits<{ close: [] }>()

const { t } = useOverviewI18n()
const { range, link } = useOverviewQuery()

const closeButton = ref<{ $el: HTMLButtonElement } | null>(null)
const previousFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null
onMounted(() => closeButton.value?.$el.focus({ preventScroll: true }))
onUnmounted(() => {
  void nextTick(() => {
    if (previousFocus?.isConnected) previousFocus.focus({ preventScroll: true })
  })
})

const activeTab = ref<UserDrawerTab>(props.initialTab)
const visitedTabs = reactive(new Set<UserDrawerTab>([props.initialTab]))

const tabs = computed<{ key: UserDrawerTab; label: string; icon: typeof ChartNoAxesCombined }[]>(() => [
  { key: 'overview', label: t('概览与趋势', 'Overview & trends'), icon: ChartNoAxesCombined },
  { key: 'consumption', label: t('消费明细', 'Consumption'), icon: ReceiptText },
  { key: 'wallet', label: t('钱包账目', 'Wallet'), icon: Wallet },
  { key: 'plans', label: t('套餐历史', 'Plans'), icon: Layers },
])

function selectTab(tab: UserDrawerTab) {
  activeTab.value = tab
  visitedTabs.add(tab)
}

const revision = ref(0)
const limit = ref(25)
const offset = ref(0)

watch(() => props.user.user_id, () => {
  offset.value = 0
  activeTab.value = props.initialTab
  visitedTabs.clear()
  visitedTabs.add(props.initialTab)
}, { flush: 'sync' })

const detailLink = computed(() => link(`/admin/user-stats/${encodeURIComponent(props.user.user_id)}`))

const drawerDescription = computed(() => {
  const parts: string[] = []
  if (props.user.email) parts.push(props.user.email)
  if (props.user.is_active === false) parts.push(t('已停用', 'Disabled'))
  parts.push(t('消费按所选时间统计 · 余额为当前值', 'Consumption follows the selected period · Balances are current'))
  return parts.join(' · ')
})

const overviewQuery = computed(() => ({
  ...range.value,
  user_id: props.user.user_id,
  payment_limit: 1,
  payment_offset: 0,
}))

const {
  data: overviewData,
  loading: overviewLoading,
  error: overviewError,
  refresh: refreshOverview,
} = useOverviewRequest(
  () => JSON.stringify([overviewQuery.value, revision.value]),
  signal => overviewApi.user(props.user.user_id, overviewQuery.value, signal),
  {
    scopeKey: () => JSON.stringify([props.user.user_id, range.value]),
    enabled: () => visitedTabs.has('overview'),
  },
)

const {
  data: wallets,
  loading: walletLoading,
  error: walletError,
  refresh: reloadWallet,
} = useOverviewRequest(
  () => JSON.stringify([props.user.user_id, revision.value]),
  signal => adminWalletApi.listWallets({ user_id: props.user.user_id, owner_type: 'user', limit: 1, offset: 0 }, signal),
  {
    scopeKey: () => props.user.user_id,
    enabled: () => visitedTabs.has('wallet'),
  },
)

const walletId = computed(() => wallets.value?.items.find(item => item.user_id === props.user.user_id)?.id)

const {
  data: transactions,
  loading: transactionsLoading,
  error: transactionsError,
  refresh: reloadTransactions,
} = useOverviewRequest(
  () => JSON.stringify([walletId.value, limit.value, offset.value, revision.value]),
  signal => walletId.value
    ? adminWalletApi.getWalletTransactions(walletId.value, { limit: limit.value, offset: offset.value }, signal)
    : Promise.resolve(null),
  {
    enabled: () => visitedTabs.has('wallet') && Boolean(walletId.value),
  },
)

const {
  data: plans,
  loading: plansLoading,
  error: plansError,
  refresh: refreshPlans,
} = useOverviewRequest(
  () => JSON.stringify([props.user.user_id, revision.value]),
  signal => usersApi.listUserPlanEntitlements(props.user.user_id, { include_inactive: true }, signal),
  {
    scopeKey: () => props.user.user_id,
    enabled: () => visitedTabs.has('plans'),
  },
)

const wallet = computed(() => transactions.value?.wallet || wallets.value?.items.find(item => item.user_id === props.user.user_id))
const balances = computed(() => [
  { label: t('余额', 'Balance'), value: walletMoney(wallet.value?.balance) },
  { label: t('充值', 'Recharge balance'), value: walletMoney(wallet.value?.recharge_balance) },
  { label: t('赠送', 'Gift balance'), value: walletMoney(wallet.value?.gift_balance) },
])
const loading = computed(() => overviewLoading.value || walletLoading.value || transactionsLoading.value || plansLoading.value)

function walletMoney(value?: number) {
  return money({ value: value == null ? null : String(value), currency: wallet.value?.currency || 'USD', basis: 'balance', status: value == null ? 'unknown' : 'known' })
}
function refresh() { revision.value += 1 }
function refreshWallet() {
  if (walletId.value && !walletError.value) void reloadTransactions()
  else void reloadWallet()
}
function changePage(value: number) {
  if (!transactionsLoading.value) offset.value = (value - 1) * limit.value
}
function resize(value: number) {
  if (transactionsLoading.value) return
  limit.value = value
  offset.value = 0
}
</script>
