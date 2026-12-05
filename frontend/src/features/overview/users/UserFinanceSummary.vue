<template>
  <div class="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
    <section
      class="flex flex-col justify-between rounded-2xl border bg-card p-5 shadow-sm transition-colors hover:border-border"
      data-user-summary="consumption"
    >
      <div>
        <div class="flex items-center justify-between gap-2">
          <p class="text-xs font-medium text-muted-foreground">
            {{ t('消费', 'Consumption') }}
          </p>
          <span class="inline-flex h-7 w-7 items-center justify-center rounded-lg bg-primary/10 text-primary">
            <Flame class="h-3.5 w-3.5" />
          </span>
        </div>
        <p class="mt-3 break-all text-2xl font-semibold tracking-tight tabular-nums">
          {{ money(summary?.billable_amount) }}
        </p>
      </div>
      <div class="mt-4 space-y-2">
        <div
          v-if="consumptionSplit"
          class="flex h-1.5 w-full overflow-hidden rounded-full bg-muted"
          :title="`${t('额度', 'Quota')} ${consumptionSplit.quotaPct.toFixed(0)}% · ${t('余额', 'Balance')} ${consumptionSplit.walletPct.toFixed(0)}%`"
        >
          <div
            class="h-full bg-primary transition-all duration-300"
            :style="{ width: `${consumptionSplit.quotaPct}%` }"
          />
          <div
            class="h-full bg-amber-500/85 transition-all duration-300"
            :style="{ width: `${consumptionSplit.walletPct}%` }"
          />
        </div>
        <div class="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-xs text-muted-foreground tabular-nums">
          <span class="inline-flex items-center gap-1.5 whitespace-nowrap">
            <span class="h-1.5 w-1.5 rounded-full bg-primary" />
            {{ t('额度', 'Quota') }} {{ money(summary?.quota_covered_amount) }}
          </span>
          <span class="inline-flex items-center gap-1.5 whitespace-nowrap">
            <span class="h-1.5 w-1.5 rounded-full bg-amber-500/85" />
            {{ t('余额', 'Balance') }} {{ money(summary?.wallet_debit_amount) }}
          </span>
        </div>
      </div>
    </section>

    <section
      class="flex flex-col justify-between rounded-2xl border bg-card p-5 shadow-sm transition-colors hover:border-border"
      data-user-summary="recharge"
    >
      <div>
        <div class="flex items-center justify-between gap-2">
          <p class="text-xs font-medium text-muted-foreground">
            {{ t('充值', 'Recharges') }}
          </p>
          <div class="flex items-center gap-1.5">
            <span
              v-if="finance && finance.recharge_count > 0"
              class="rounded-full bg-muted px-2 py-0.5 text-[11px] font-medium text-muted-foreground tabular-nums"
            >
              {{ finance.recharge_count }} {{ t('笔', 'orders') }}
            </span>
            <span class="inline-flex h-7 w-7 items-center justify-center rounded-lg bg-emerald-500/10 text-emerald-600 dark:text-emerald-400">
              <CreditCard class="h-3.5 w-3.5" />
            </span>
          </div>
        </div>
        <p class="mt-3 break-all text-2xl font-semibold tracking-tight tabular-nums">
          {{ money(finance?.recharge_amount) }}
        </p>
      </div>
      <div class="mt-4 flex flex-wrap items-center justify-between gap-x-3 gap-y-1 border-t border-border/50 pt-2.5 text-xs text-muted-foreground tabular-nums">
        <span class="whitespace-nowrap">{{ t('套餐', 'Plans') }} {{ money(finance?.plan_purchase_amount) }}</span>
        <span class="whitespace-nowrap">{{ t('赠送', 'Gifts') }} {{ money(finance?.gift_credit_amount) }}</span>
      </div>
    </section>

    <section
      class="flex flex-col justify-between rounded-2xl border bg-card p-5 shadow-sm transition-colors hover:border-border"
      data-user-summary="balance"
    >
      <div>
        <div class="flex items-center justify-between gap-2">
          <div class="flex items-center gap-1.5">
            <p class="text-xs font-medium text-muted-foreground">
              {{ t('余额', 'Balance') }}
            </p>
            <span class="rounded-full bg-blue-500/10 px-1.5 py-0.5 text-[10px] font-medium text-blue-600 dark:text-blue-400">
              {{ t('实时', 'Current') }}
            </span>
          </div>
          <span class="inline-flex h-7 w-7 items-center justify-center rounded-lg bg-blue-500/10 text-blue-600 dark:text-blue-400">
            <Wallet class="h-3.5 w-3.5" />
          </span>
        </div>
        <p class="mt-3 break-all text-2xl font-semibold tracking-tight tabular-nums">
          {{ money(finance?.wallet_balance) }}
        </p>
      </div>
      <div class="mt-4 flex flex-wrap items-center justify-between gap-x-3 gap-y-1 border-t border-border/50 pt-2.5 text-xs text-muted-foreground tabular-nums">
        <span class="whitespace-nowrap">{{ t('充值', 'Recharges') }} {{ money(finance?.recharge_balance) }}</span>
        <span class="whitespace-nowrap">{{ t('赠送', 'Gifts') }} {{ money(finance?.gift_balance) }}</span>
      </div>
    </section>

    <section
      class="flex flex-col justify-between rounded-2xl border bg-card p-5 shadow-sm transition-colors hover:border-border"
      data-user-summary="activity"
    >
      <div>
        <div class="flex items-center justify-between gap-2">
          <p class="text-xs font-medium text-muted-foreground">
            {{ detail ? t('请求', 'Requests') : t('活跃用户', 'Active users') }}
          </p>
          <div class="flex items-center gap-1.5">
            <span
              v-if="activityBadge"
              class="rounded-full bg-muted px-2 py-0.5 text-[11px] font-medium text-muted-foreground tabular-nums"
            >
              {{ activityBadge }}
            </span>
            <span class="inline-flex h-7 w-7 items-center justify-center rounded-lg bg-violet-500/10 text-violet-600 dark:text-violet-400">
              <Activity
                v-if="detail"
                class="h-3.5 w-3.5"
              />
              <Users
                v-else
                class="h-3.5 w-3.5"
              />
            </span>
          </div>
        </div>
        <p
          class="mt-3 text-2xl font-semibold tracking-tight tabular-nums"
          :title="detail ? undefined : t('活跃用户 / 总用户', 'Active users / Total users')"
        >
          {{ count(detail ? summary?.request_count : activeUserCount) }}<span
            v-if="!detail"
            class="ml-1.5 text-sm font-normal text-muted-foreground"
          >/ {{ count(userCount) }}</span>
        </p>
      </div>
      <div class="mt-4 flex flex-wrap items-center justify-between gap-x-3 gap-y-1 border-t border-border/50 pt-2.5 text-xs text-muted-foreground tabular-nums">
        <span class="whitespace-nowrap">{{ detail ? t('成功', 'Successful') : t('请求', 'Requests') }} {{ count(detail ? summary?.successful_request_count : summary?.request_count) }}</span>
        <span class="whitespace-nowrap">Tokens {{ count(summary?.total_tokens) }}</span>
      </div>
    </section>
  </div>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import { Activity, CreditCard, Flame, Users, Wallet } from 'lucide-vue-next'
import type { OverviewMetrics, OverviewUserFinance } from '@/api/overview'
import { count, money } from '../format'
import { useOverviewI18n } from '../i18n'

const props = defineProps<{
  summary?: OverviewMetrics | null
  finance?: OverviewUserFinance | null
  userCount?: number
  activeUserCount?: number
  detail?: boolean
}>()

const { t } = useOverviewI18n()

const consumptionSplit = computed(() => {
  const quota = Number(props.summary?.quota_covered_amount?.value)
  const wallet = Number(props.summary?.wallet_debit_amount?.value)
  if (!Number.isFinite(quota) || !Number.isFinite(wallet)) return null
  const total = quota + wallet
  if (total <= 0) return null
  const quotaPct = Math.max(0, Math.min(100, (quota / total) * 100))
  return { quotaPct, walletPct: 100 - quotaPct }
})

const activityBadge = computed(() => {
  if (props.detail) {
    const total = props.summary?.request_count ?? 0
    const success = props.summary?.successful_request_count ?? 0
    if (total <= 0) return null
    return `${((success / total) * 100).toFixed(1)}% ${t('成功', 'OK')}`
  }
  const total = props.userCount ?? 0
  const active = props.activeUserCount ?? 0
  if (total <= 0) return null
  return `${((active / total) * 100).toFixed(1)}% ${t('活跃', 'active')}`
})
</script>
