<template>
  <section
    class="space-y-4"
    data-user-reports
  >
    <div
      v-if="!hideHeader"
      class="flex flex-wrap items-center justify-between gap-3"
    >
      <div class="flex flex-wrap items-center gap-2">
        <h2 class="text-sm font-semibold">
          {{ t('趋势与模型分布', 'Trends & model distribution') }}
        </h2>
        <span
          v-if="!userId"
          class="inline-flex items-center rounded-full border border-border/70 bg-muted/40 px-2.5 py-0.5 text-[11px] text-muted-foreground"
        >
          {{ t('全站用量 · 含独立余额 Key · 不受用户筛选影响', 'Installation usage · Includes standalone keys · Independent of user filters') }}
        </span>
      </div>
      <Button
        v-if="!hideExport"
        variant="outline"
        size="sm"
        :disabled="exporting"
        @click="exportCsv('breakdown', modelQuery)"
      >
        <Download class="mr-2 h-4 w-4" />{{ t('导出模型报表', 'Export model report') }}
      </Button>
    </div>
    <OverviewStatus
      v-if="!hideExport"
      :error="exportError"
    />
    <div class="grid min-w-0 gap-4 xl:grid-cols-2">
      <section
        class="flex min-w-0 flex-col rounded-2xl border bg-card p-5 shadow-sm"
        data-user-report="consumption"
      >
        <div class="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h3 class="text-sm font-medium">
              {{ trendTitle }}
            </h3>
            <p class="mt-0.5 text-xs text-muted-foreground">
              {{ trendSubtitle }}
            </p>
          </div>
          <div
            class="inline-flex items-center rounded-lg border border-border/70 bg-muted/40 p-0.5"
            role="group"
            :aria-label="t('切换趋势指标', 'Switch trend metric')"
          >
            <button
              v-for="option in metricOptions"
              :key="option.key"
              type="button"
              class="rounded-md px-2.5 py-1 text-xs font-medium transition-colors"
              :class="activeMetric === option.key
                ? 'bg-background text-foreground shadow-xs'
                : 'text-muted-foreground hover:text-foreground'"
              :data-trend-metric="option.key"
              @click="activeMetric = option.key"
            >
              {{ option.label }}
            </button>
          </div>
        </div>
        <OverviewStatus
          :error="seriesError"
          @retry="refreshSeries"
        />
        <div
          v-if="series?.data.items.length"
          class="mt-4 min-w-0 flex-1"
          :class="compact ? 'h-56' : 'h-64'"
        >
          <LineChart
            :data="trendChart"
            :options="trendOptions"
          />
        </div>
        <div
          v-else
          class="mt-4 flex flex-1 items-center justify-center rounded-xl border border-dashed border-border/60 text-sm text-muted-foreground"
          :class="compact ? 'min-h-56' : 'min-h-64'"
        >
          {{ seriesLoading ? t('加载中', 'Loading') : seriesError ? t('消费报表暂不可用', 'Consumption report unavailable') : t('此时间范围暂无使用数据', 'No usage in this period') }}
        </div>
      </section>

      <section
        class="flex min-w-0 flex-col rounded-2xl border bg-card p-5 shadow-sm"
        data-user-report="models"
      >
        <div class="flex items-start justify-between gap-3">
          <div>
            <h3 class="text-sm font-medium">
              {{ t('热门模型分布', 'Top models') }}
            </h3>
            <p class="mt-0.5 text-xs text-muted-foreground">
              {{ t('按 Token 用量排列 · 前 8 个模型', 'By token usage · Top 8 models') }}
            </p>
          </div>
          <span
            v-if="modelRows.length"
            class="rounded-full bg-muted/60 px-2.5 py-0.5 text-[11px] font-medium text-muted-foreground tabular-nums"
          >
            {{ modelRows.length }} {{ t('个模型', 'models') }}
          </span>
        </div>
        <OverviewStatus
          :error="modelsError"
          @retry="refreshModels"
        />
        <div
          v-if="modelRows.length"
          class="mt-4 flex-1 space-y-2.5 overflow-y-auto pr-1"
          :class="compact ? 'max-h-56' : 'max-h-64'"
        >
          <div
            v-for="(item, index) in modelRows"
            :key="item.key"
            class="group rounded-xl border border-transparent bg-muted/25 px-3 py-2 transition-colors hover:border-border/70 hover:bg-muted/45"
          >
            <div class="flex items-center justify-between gap-3 text-xs">
              <div class="flex min-w-0 items-center gap-2">
                <span
                  class="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-md text-[11px] font-semibold tabular-nums"
                  :class="index === 0
                    ? 'bg-primary/15 text-primary'
                    : index < 3
                      ? 'bg-amber-500/15 text-amber-700 dark:text-amber-300'
                      : 'bg-muted text-muted-foreground'"
                >
                  {{ index + 1 }}
                </span>
                <span
                  class="truncate font-medium text-foreground"
                  :title="item.name"
                >
                  {{ item.name }}
                </span>
              </div>
              <div class="flex shrink-0 items-center gap-3 text-[11px] text-muted-foreground tabular-nums">
                <span :title="t('请求数', 'Requests')">{{ count(item.requests) }} {{ t('次', 'req') }}</span>
                <span :title="'Tokens'">{{ compactCount(item.tokens) }} tok</span>
                <span class="min-w-[60px] text-right font-semibold text-foreground">{{ money(item.billable) }}</span>
              </div>
            </div>
            <div class="mt-1.5 flex items-center gap-2">
              <div class="h-1.5 flex-1 overflow-hidden rounded-full bg-muted">
                <div
                  class="h-full rounded-full transition-all duration-300"
                  :class="index === 0 ? 'bg-primary' : 'bg-primary/65'"
                  :style="{ width: `${Math.max(item.barPct, item.tokens > 0 ? 2 : 0)}%` }"
                />
              </div>
              <span class="w-10 text-right text-[11px] text-muted-foreground tabular-nums">
                {{ item.sharePct.toFixed(1) }}%
              </span>
            </div>
          </div>
        </div>
        <div
          v-else
          class="mt-4 flex flex-1 items-center justify-center rounded-xl border border-dashed border-border/60 text-sm text-muted-foreground"
          :class="compact ? 'min-h-56' : 'min-h-64'"
        >
          {{ modelsLoading ? t('加载中', 'Loading') : modelsError ? t('模型报表暂不可用', 'Model report unavailable') : t('此时间范围暂无模型使用', 'No model usage in this period') }}
        </div>
      </section>
    </div>
    <slot name="additional" />
  </section>
</template>

<script setup lang="ts">
import { computed, ref } from 'vue'
import type { ChartOptions } from 'chart.js'
import { Download } from 'lucide-vue-next'
import { Button } from '@/components/ui'
import { overviewApi } from '@/api/overview'
import LineChart from '@/components/charts/LineChart.vue'
import OverviewStatus from '../components/OverviewStatus.vue'
import { useOverviewQuery } from '../query'
import { useOverviewRequest } from '../useOverviewRequest'
import { useOverviewExport } from '../useOverviewExport'
import { useOverviewI18n } from '../i18n'
import { count, money, timestamp } from '../format'

type TrendMetric = 'billable' | 'requests' | 'tokens'

const props = defineProps<{
  userId?: string
  revision: number
  hideHeader?: boolean
  hideExport?: boolean
  compact?: boolean
}>()

const { t } = useOverviewI18n()
const { range, relativePreset } = useOverviewQuery()
const activeMetric = ref<TrendMetric>('billable')

const metricOptions = computed<{ key: TrendMetric; label: string }[]>(() => [
  { key: 'billable', label: t('消费', 'Cost') },
  { key: 'requests', label: t('请求数', 'Requests') },
  { key: 'tokens', label: 'Tokens' },
])

const requestQuery = computed(() => ({
  ...range.value,
  user_id: props.userId,
  granularity: Date.parse(range.value.to) - Date.parse(range.value.from) <= 48 * 3_600_000 ? 'hour' as const : 'day' as const,
}))
const modelQuery = computed(() => ({
  ...requestQuery.value,
  group_by: 'model',
  sort: 'total_tokens',
  order: 'desc' as const,
  limit: 8,
  offset: 0,
}))
const scope = computed(() => JSON.stringify({
  user: props.userId,
  ...(relativePreset.value ? { preset: relativePreset.value, timezone: range.value.timezone } : range.value),
}))

const { data: series, loading: seriesLoading, error: seriesError, refresh: refreshSeries } = useOverviewRequest(
  () => JSON.stringify([requestQuery.value, props.revision]),
  signal => overviewApi.timeseries(requestQuery.value, signal),
  { scopeKey: scope },
)
const { data: models, loading: modelsLoading, error: modelsError, refresh: refreshModels } = useOverviewRequest(
  () => JSON.stringify([modelQuery.value, props.revision]),
  signal => overviewApi.breakdown(modelQuery.value, signal),
  { scopeKey: scope },
)
const { exporting, exportError, exportCsv } = useOverviewExport()

const trendTitle = computed(() => {
  if (activeMetric.value === 'requests') return t('请求趋势', 'Request trend')
  if (activeMetric.value === 'tokens') return t('Token 趋势', 'Token trend')
  return t('消费趋势', 'Consumption trend')
})

const trendSubtitle = computed(() => {
  const unit = requestQuery.value.granularity === 'hour' ? t('按小时统计', 'Hourly buckets') : t('按天统计', 'Daily buckets')
  if (activeMetric.value === 'requests') return `${t('总请求数', 'Total requests')} · ${unit}`
  if (activeMetric.value === 'tokens') return `${t('总 Token 消耗', 'Total tokens')} · ${unit}`
  return `${t('计费消费 · USD', 'Billable consumption · USD')} · ${unit}`
})

const trendChart = computed(() => {
  const items = series.value?.data.items || []
  const labels = items.map(item => timestamp(item.bucket_start, range.value.timezone))
  if (activeMetric.value === 'requests') {
    return {
      labels,
      datasets: [{
        label: t('请求数', 'Requests'),
        data: items.map(item => item.request_count ?? 0),
        borderColor: '#2563eb',
        backgroundColor: 'rgba(37, 99, 235, 0.12)',
        pointRadius: 2,
        pointHoverRadius: 4,
        borderWidth: 2,
        tension: 0.2,
      }],
    }
  }
  if (activeMetric.value === 'tokens') {
    return {
      labels,
      datasets: [{
        label: 'Tokens',
        data: items.map(item => item.total_tokens ?? null),
        borderColor: '#10b981',
        backgroundColor: 'rgba(16, 185, 129, 0.12)',
        pointRadius: 2,
        pointHoverRadius: 4,
        borderWidth: 2,
        tension: 0.2,
      }],
    }
  }
  return {
    labels,
    datasets: [{
      label: t('消费 (USD)', 'Consumption (USD)'),
      data: items.map(item => {
        const value = item.billable_amount?.value
        return value == null || !Number.isFinite(Number(value)) ? null : Number(value)
      }),
      borderColor: '#cb694b',
      backgroundColor: 'rgba(203, 105, 75, 0.12)',
      pointRadius: 2,
      pointHoverRadius: 4,
      borderWidth: 2,
      tension: 0.2,
    }],
  }
})

const trendOptions = computed<ChartOptions<'line'>>(() => ({
  plugins: {
    legend: { display: false },
  },
  scales: {
    x: {
      grid: { display: false },
      ticks: { maxTicksLimit: 7, maxRotation: 0, color: 'rgb(107, 114, 128)' },
    },
    y: {
      beginAtZero: true,
      grid: { color: 'rgba(156, 163, 175, 0.12)' },
      ticks: { color: 'rgb(107, 114, 128)' },
    },
  },
}))

const modelRows = computed(() => {
  const items = models.value?.data.items || []
  const totalTokens = items.reduce((sum, item) => sum + Math.max(0, item.total_tokens ?? 0), 0)
  const maxTokens = items.reduce((max, item) => Math.max(max, item.total_tokens ?? 0), 0)
  return items.map((item, idx) => {
    const tokens = item.total_tokens ?? 0
    return {
      key: `${item.id ?? '__unknown__'}-${idx}`,
      name: item.label || item.id || t('未知模型', 'Unknown model'),
      requests: item.request_count,
      tokens,
      billable: item.billable_amount,
      barPct: maxTokens > 0 ? (tokens / maxTokens) * 100 : 0,
      sharePct: totalTokens > 0 ? (tokens / totalTokens) * 100 : 0,
    }
  })
})

function compactCount(value: number | null | undefined): string {
  if (value == null) return '-'
  if (value >= 1_000_000) return `${(value / 1_000_000).toFixed(2)}M`
  if (value >= 1_000) return `${(value / 1_000).toFixed(1)}K`
  return count(value)
}
</script>
