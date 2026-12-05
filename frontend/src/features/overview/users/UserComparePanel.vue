<template>
  <section
    v-if="users.length"
    class="rounded-2xl border bg-card p-5 shadow-sm"
    data-user-compare-panel
  >
    <div class="flex flex-wrap items-start justify-between gap-3">
      <div class="min-w-0">
        <div class="flex flex-wrap items-center gap-2">
          <h3 class="text-sm font-semibold">
            {{ t('多用户趋势对比', 'User trend comparison') }}
          </h3>
          <span class="rounded-full bg-muted px-2 py-0.5 text-[11px] font-medium text-muted-foreground tabular-nums">
            {{ users.length }} / 4
          </span>
        </div>
        <p class="mt-0.5 text-xs text-muted-foreground">
          {{ t('在下方用户列表中点击对比按钮增减对象，最多同时对比 4 位用户', 'Toggle users from the table below to compare up to 4 users side by side') }}
        </p>
      </div>
      <div class="flex flex-wrap items-center gap-2">
        <div
          class="inline-flex items-center rounded-lg border border-border/70 bg-muted/40 p-0.5"
          role="group"
          :aria-label="t('对比指标', 'Comparison metric')"
        >
          <button
            v-for="option in metricOptions"
            :key="option.key"
            type="button"
            class="rounded-md px-2.5 py-1 text-xs font-medium transition-colors"
            :class="metric === option.key
              ? 'bg-background text-foreground shadow-xs'
              : 'text-muted-foreground hover:text-foreground'"
            @click="metric = option.key"
          >
            {{ option.label }}
          </button>
        </div>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          class="h-8 text-xs text-muted-foreground hover:text-foreground"
          @click="$emit('clear')"
        >
          {{ t('清空对比', 'Clear') }}
        </Button>
      </div>
    </div>

    <div class="mt-3 flex flex-wrap items-center gap-2">
      <span
        v-for="(user, index) in users"
        :key="user.user_id"
        class="inline-flex items-center gap-1.5 rounded-full border border-border/70 bg-muted/40 py-1 pl-2.5 pr-1.5 text-xs font-medium"
      >
        <span
          class="h-2 w-2 rounded-full"
          :style="{ backgroundColor: palette[index % palette.length] }"
        />
        <span class="max-w-40 truncate">{{ user.username }}</span>
        <button
          type="button"
          class="inline-flex h-4 w-4 items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
          :aria-label="`${t('移除对比', 'Remove from comparison')} ${user.username}`"
          @click="$emit('remove', user.user_id)"
        >
          <X class="h-3 w-3" />
        </button>
      </span>
    </div>

    <OverviewStatus
      :error="error"
      @retry="load"
    />

    <div
      v-if="hasPoints"
      class="mt-4 h-64 min-w-0"
    >
      <LineChart
        :data="chartData"
        :options="chartOptions"
      />
    </div>
    <div
      v-else
      class="mt-4 flex h-48 items-center justify-center rounded-xl border border-dashed border-border/60 text-sm text-muted-foreground"
    >
      {{ loading ? t('加载对比数据中', 'Loading comparison') : error ? t('对比数据暂不可用', 'Comparison unavailable') : t('所选用户在当前时间范围内暂无使用数据', 'No usage for selected users in this period') }}
    </div>
  </section>
</template>

<script setup lang="ts">
import { computed, onScopeDispose, ref, watch } from 'vue'
import type { ChartOptions } from 'chart.js'
import { X } from 'lucide-vue-next'
import { Button } from '@/components/ui'
import LineChart from '@/components/charts/LineChart.vue'
import { overviewApi, type OverviewRange, type OverviewSeriesPoint } from '@/api/overview'
import OverviewStatus from '../components/OverviewStatus.vue'
import { useOverviewI18n } from '../i18n'
import { timestamp } from '../format'

export interface CompareUser {
  user_id: string
  username: string
}

type CompareMetric = 'billable' | 'requests' | 'tokens'

const props = defineProps<{
  users: CompareUser[]
  range: OverviewRange
  revision: number
}>()

defineEmits<{
  remove: [userId: string]
  clear: []
}>()

const { t } = useOverviewI18n()
const palette = ['#cb694b', '#2563eb', '#10b981', '#d97706']
const metric = ref<CompareMetric>('billable')
const seriesByUser = ref<Record<string, OverviewSeriesPoint[]>>({})
const loading = ref(false)
const error = ref<string | null>(null)

const metricOptions = computed<{ key: CompareMetric; label: string }[]>(() => [
  { key: 'billable', label: t('消费', 'Cost') },
  { key: 'requests', label: t('请求数', 'Requests') },
  { key: 'tokens', label: 'Tokens' },
])

let controller: AbortController | null = null
let generation = 0

async function load() {
  controller?.abort()
  if (!props.users.length) {
    seriesByUser.value = {}
    loading.value = false
    error.value = null
    return
  }
  controller = new AbortController()
  const signal = controller.signal
  const current = ++generation
  loading.value = true
  error.value = null
  const granularity = Date.parse(props.range.to) - Date.parse(props.range.from) <= 48 * 3_600_000 ? 'hour' as const : 'day' as const
  try {
    const entries = await Promise.all(
      props.users.map(async user => {
        const res = await overviewApi.timeseries({ ...props.range, user_id: user.user_id, granularity }, signal)
        return [user.user_id, res.data.items || []] as const
      }),
    )
    if (current !== generation) return
    seriesByUser.value = Object.fromEntries(entries)
  } catch (cause) {
    if (current !== generation || signal.aborted) return
    const response = cause as { response?: { data?: { detail?: string; message?: string } }; message?: string }
    error.value = response.response?.data?.detail || response.response?.data?.message || response.message || 'Request failed'
  } finally {
    if (current === generation) loading.value = false
  }
}

watch(
  () => JSON.stringify([props.users.map(u => u.user_id), props.range, props.revision]),
  () => { void load() },
  { immediate: true },
)

onScopeDispose(() => {
  generation += 1
  controller?.abort()
})

const bucketStarts = computed(() => {
  const buckets = new Set<string>()
  for (const user of props.users) {
    for (const point of seriesByUser.value[user.user_id] || []) {
      buckets.add(point.bucket_start)
    }
  }
  return [...buckets].sort((a, b) => Date.parse(a) - Date.parse(b))
})

const hasPoints = computed(() => bucketStarts.value.length > 0)

function readValue(point: OverviewSeriesPoint | undefined): number | null {
  if (!point) return 0
  if (metric.value === 'requests') return point.request_count ?? 0
  if (metric.value === 'tokens') return point.total_tokens ?? null
  const value = point.billable_amount?.value
  return value == null || !Number.isFinite(Number(value)) ? null : Number(value)
}

const chartData = computed(() => {
  const labels = bucketStarts.value.map(bucket => timestamp(bucket, props.range.timezone))
  return {
    labels,
    datasets: props.users.map((user, index) => {
      const pointMap = new Map((seriesByUser.value[user.user_id] || []).map(p => [p.bucket_start, p]))
      const color = palette[index % palette.length]
      return {
        label: user.username,
        data: bucketStarts.value.map(bucket => readValue(pointMap.get(bucket))),
        borderColor: color,
        backgroundColor: color,
        pointRadius: 2,
        pointHoverRadius: 4,
        borderWidth: 2,
        tension: 0.2,
      }
    }),
  }
})

const chartOptions = computed<ChartOptions<'line'>>(() => ({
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
</script>
