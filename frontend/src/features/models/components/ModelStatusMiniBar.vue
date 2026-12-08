<template>
  <TooltipProvider :delay-duration="150">
    <Popover
      v-if="interactive"
      :open="popoverOpen"
      @update:open="handlePopoverOpenChange"
    >
      <Tooltip>
        <div class="relative inline-flex flex-col min-w-[126px] max-w-[164px] w-full">
          <TooltipTrigger as-child>
            <PopoverTrigger as-child>
              <button
                type="button"
                class="inline-flex flex-col gap-1 w-full text-left rounded-md px-1.5 py-1 hover:bg-muted focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring transition-colors cursor-pointer"
                data-testid="model-status-mini-bar"
                @mousedown.stop
                @click.stop
                @mouseleave="hoveredBucketIndex = null"
              >
                <div
                  class="flex items-center gap-1.5 h-3.5 text-xs leading-none"
                  :class="showReset ? 'pr-5' : ''"
                >
                  <span class="inline-flex items-center gap-1.5 min-w-0">
                    <span
                      class="w-1.5 h-1.5 rounded-full shrink-0"
                      :class="statusDotClass"
                    />
                    <span
                      class="font-medium truncate"
                      :class="statusTextClass"
                    >{{ statusLabel }}</span>
                  </span>
                </div>
                <div
                  class="flex items-center gap-[2px] h-2 w-full"
                  aria-hidden="true"
                >
                  <span
                    v-for="(bucket, idx) in resolvedBuckets"
                    :key="idx"
                    class="flex-1 h-full rounded-[2px] transition-opacity"
                    :class="[
                      bucketBarClass(bucket.status),
                      hoveredBucketIndex !== null && hoveredBucketIndex !== idx ? 'opacity-60' : 'opacity-100',
                    ]"
                    :data-bucket-status="bucket.status"
                    @mouseenter="hoveredBucketIndex = idx"
                  />
                </div>
              </button>
            </PopoverTrigger>
          </TooltipTrigger>
          <button
            v-if="showReset"
            type="button"
            class="absolute right-1.5 top-1 z-10 inline-flex h-3.5 w-3.5 items-center justify-center rounded text-muted-foreground transition-colors hover:bg-background hover:text-foreground disabled:pointer-events-none disabled:opacity-40"
            :title="t('models.status.resetButtonTitle')"
            :aria-label="t('models.status.resetButtonTitle')"
            :disabled="!isActive || resetDisabled || resetting"
            :data-testid="resetTestId || 'model-status-reset-button'"
            @mousedown.stop
            @click.stop="emit('reset')"
          >
            <Loader2
              v-if="resetting"
              class="h-3 w-3 animate-spin"
            />
            <RotateCcw
              v-else
              class="h-3 w-3"
            />
          </button>
        </div>
        <TooltipContent
          v-if="!popoverOpen"
          side="top"
          class="max-w-[260px] p-2.5 text-xs space-y-1.5"
        >
          <div class="flex items-center justify-between gap-3">
            <span class="font-medium">{{ statusLabel }}</span>
            <span class="text-muted-foreground">
              {{ t('models.status.windowSummary', { hours: resolvedStatus.lookback_hours, segments: resolvedStatus.segments }) }}
            </span>
          </div>
          <div
            v-if="adminUnavailableDetail"
            class="text-rose-500 dark:text-rose-400"
          >
            {{ adminUnavailableDetail }}
          </div>
          <div
            v-else-if="resolvedStatus.status === 'disabled'"
            class="text-muted-foreground"
          >
            {{ t('models.status.disabledHint') }}
          </div>
          <div
            v-else-if="resolvedStatus.status === 'unknown'"
            class="text-muted-foreground"
          >
            {{ t('models.status.unknownHint') }}
          </div>
          <div
            v-else-if="resolvedStatus.has_traffic"
            class="space-y-0.5 text-muted-foreground"
          >
            <div class="flex items-center justify-between gap-4">
              <span>{{ t('models.status.successRate') }}</span>
              <span class="font-mono text-foreground">{{ formattedOverallRate }}</span>
            </div>
            <div
              v-if="typeof resolvedStatus.request_count === 'number'"
              class="flex items-center justify-between gap-4"
            >
              <span>{{ t('models.status.requestsAndFailures') }}</span>
              <span class="font-mono text-foreground">
                {{ resolvedStatus.request_count }} / {{ resolvedStatus.failed_count ?? 0 }}
              </span>
            </div>
            <div
              v-if="resolvedStatus.avg_latency_ms !== null"
              class="flex items-center justify-between gap-4"
            >
              <span>{{ t('models.status.avgLatency') }}</span>
              <span class="font-mono text-foreground">{{ formatLatency(resolvedStatus.avg_latency_ms) }}</span>
            </div>
          </div>
          <div
            v-else
            class="text-muted-foreground"
          >
            {{ t('models.status.noRecentTraffic') }}
          </div>

          <div
            v-if="hoveredBucket && resolvedStatus.status !== 'disabled' && resolvedStatus.status !== 'unavailable' && resolvedStatus.status !== 'unknown'"
            class="pt-1.5 border-t border-border/60 space-y-0.5"
          >
            <div class="flex items-center justify-between gap-3 text-[11px] text-muted-foreground">
              <span>{{ formatBucketRange(hoveredBucket) }}</span>
              <span
                class="font-medium"
                :class="statusTextColorFor(hoveredBucket.status)"
              >{{ statusLabelFor(hoveredBucket.status) }}</span>
            </div>
            <div
              v-if="hoveredBucket.has_traffic"
              class="flex items-center justify-between gap-3 text-[11px] text-muted-foreground"
            >
              <span>{{ t('models.status.bucketRate', { rate: formatRate(hoveredBucket.success_rate) }) }}</span>
              <span
                v-if="typeof hoveredBucket.request_count === 'number'"
                class="font-mono"
              >
                {{ hoveredBucket.request_count }} / {{ hoveredBucket.failed_count ?? 0 }}
              </span>
            </div>
            <div
              v-else
              class="text-[11px] text-muted-foreground"
            >
              {{ t('models.status.bucketNoRequests') }}
            </div>
          </div>

          <div class="pt-1 border-t border-border/60 text-[11px] text-muted-foreground">
            {{ t('models.status.clickToConfigure') }}
          </div>
        </TooltipContent>
      </Tooltip>

      <PopoverContent
        align="start"
        class="w-72 p-3.5"
      >
        <div
          class="space-y-3"
          @mousedown.stop
          @click.stop
        >
        <div class="space-y-0.5">
          <div class="text-sm font-semibold">
            {{ t('models.status.configTitle') }}
          </div>
          <p class="text-xs text-muted-foreground">
            {{ t('models.status.configDescription') }}
          </p>
        </div>

        <div class="space-y-1.5">
          <div class="flex items-center justify-between text-xs">
            <label
              for="model-status-lookback"
              class="font-medium"
            >{{ t('models.status.lookbackHours') }}</label>
            <span class="text-muted-foreground font-mono">1 - 168 h</span>
          </div>
          <div class="flex flex-wrap gap-1">
            <Button
              v-for="preset in LOOKBACK_PRESETS"
              :key="preset"
              type="button"
              size="sm"
              :variant="draftLookbackHours === preset ? 'default' : 'outline'"
              class="h-6 px-2 text-xs"
              @click="draftLookbackHours = preset"
            >
              {{ preset }}h
            </Button>
          </div>
          <Input
            id="model-status-lookback"
            v-model.number="draftLookbackHours"
            type="number"
            min="1"
            max="168"
            class="h-8 text-xs font-mono"
          />
        </div>

        <div class="space-y-1.5">
          <div class="flex items-center justify-between text-xs">
            <label
              for="model-status-segments"
              class="font-medium"
            >{{ t('models.status.segmentsCount') }}</label>
            <span class="text-muted-foreground font-mono">4 - 48</span>
          </div>
          <div class="flex flex-wrap gap-1">
            <Button
              v-for="preset in SEGMENT_PRESETS"
              :key="preset"
              type="button"
              size="sm"
              :variant="draftSegments === preset ? 'default' : 'outline'"
              class="h-6 px-2 text-xs"
              @click="draftSegments = preset"
            >
              {{ preset }}
            </Button>
          </div>
          <Input
            id="model-status-segments"
            v-model.number="draftSegments"
            type="number"
            min="4"
            max="48"
            class="h-8 text-xs font-mono"
          />
        </div>

        <div class="text-[11px] text-muted-foreground">
          {{ perSegmentSummary }}
        </div>

        <div class="flex items-center justify-end gap-2 pt-1">
          <Button
            type="button"
            variant="ghost"
            size="sm"
            class="h-7 px-2.5 text-xs"
            @click="popoverOpen = false"
          >
            {{ t('common.cancel') }}
          </Button>
          <Button
            type="button"
            size="sm"
            class="h-7 px-3 text-xs"
            :disabled="!isDraftValid || savingConfig"
            data-testid="model-status-config-save"
            @click="submitConfig"
          >
            <Loader2
              v-if="savingConfig"
              class="w-3 h-3 mr-1 animate-spin"
            />
            {{ t('common.save') }}
          </Button>
        </div>
        </div>
      </PopoverContent>
    </Popover>

    <Tooltip v-else>
      <TooltipTrigger as-child>
        <div
          class="inline-flex flex-col gap-1 min-w-[118px] max-w-[156px] w-full text-left"
          data-testid="model-status-mini-bar"
          @mouseleave="hoveredBucketIndex = null"
        >
          <div class="flex items-center gap-1.5 text-xs leading-none">
            <span class="inline-flex items-center gap-1.5 min-w-0">
              <span
                class="w-1.5 h-1.5 rounded-full shrink-0"
                :class="statusDotClass"
              />
              <span
                class="font-medium truncate"
                :class="statusTextClass"
              >{{ statusLabel }}</span>
            </span>
          </div>
          <div
            class="flex items-center gap-[2px] h-2 w-full"
            aria-hidden="true"
          >
            <span
              v-for="(bucket, idx) in resolvedBuckets"
              :key="idx"
              class="flex-1 h-full rounded-[2px] transition-opacity"
              :class="[
                bucketBarClass(bucket.status),
                hoveredBucketIndex !== null && hoveredBucketIndex !== idx ? 'opacity-60' : 'opacity-100',
              ]"
              :data-bucket-status="bucket.status"
              @mouseenter="hoveredBucketIndex = idx"
            />
          </div>
        </div>
      </TooltipTrigger>
      <TooltipContent
        side="top"
        class="max-w-[240px] p-2.5 text-xs space-y-1.5"
      >
        <div class="flex items-center justify-between gap-3">
          <span class="font-medium">{{ statusLabel }}</span>
          <span class="text-muted-foreground">
            {{ t('models.status.windowSummary', { hours: resolvedStatus.lookback_hours, segments: resolvedStatus.segments }) }}
          </span>
        </div>
        <div
          v-if="resolvedStatus.status === 'unavailable'"
          class="text-rose-500 dark:text-rose-400"
        >
          {{ t('models.status.userUnavailableHint') }}
        </div>
        <div
          v-else-if="resolvedStatus.status === 'unknown'"
          class="text-muted-foreground"
        >
          {{ t('models.status.unknownHint') }}
        </div>
        <div
          v-else-if="resolvedStatus.has_traffic"
          class="space-y-0.5 text-muted-foreground"
        >
          <div class="flex items-center justify-between gap-4">
            <span>{{ t('models.status.successRate') }}</span>
            <span class="font-mono text-foreground">{{ formattedOverallRate }}</span>
          </div>
          <div
            v-if="resolvedStatus.avg_latency_ms !== null"
            class="flex items-center justify-between gap-4"
          >
            <span>{{ t('models.status.avgLatency') }}</span>
            <span class="font-mono text-foreground">{{ formatLatency(resolvedStatus.avg_latency_ms) }}</span>
          </div>
        </div>
        <div
          v-else
          class="text-muted-foreground"
        >
          {{ t('models.status.noRecentTraffic') }}
        </div>

        <div
          v-if="hoveredBucket && resolvedStatus.status !== 'unavailable' && resolvedStatus.status !== 'unknown'"
          class="pt-1.5 border-t border-border/60 space-y-0.5"
        >
          <div class="flex items-center justify-between gap-3 text-[11px] text-muted-foreground">
            <span>{{ formatBucketRange(hoveredBucket) }}</span>
            <span
              class="font-medium"
              :class="statusTextColorFor(hoveredBucket.status)"
            >{{ statusLabelFor(hoveredBucket.status) }}</span>
          </div>
          <div
            v-if="hoveredBucket.has_traffic"
            class="text-[11px] text-muted-foreground"
          >
            {{ t('models.status.bucketRate', { rate: formatRate(hoveredBucket.success_rate) }) }}
          </div>
          <div
            v-else
            class="text-[11px] text-muted-foreground"
          >
            {{ t('models.status.bucketNoRequests') }}
          </div>
        </div>
      </TooltipContent>
    </Tooltip>
  </TooltipProvider>
</template>

<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { Loader2, RotateCcw } from 'lucide-vue-next'
import {
  Button,
  Input,
  Popover,
  PopoverContent,
  PopoverTrigger,
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from '@/components/ui'
import type {
  ModelRuntimeStatus,
  ModelRuntimeStatusValue,
  ModelStatusBarConfig,
  ModelStatusBucket,
} from '@/api/global-models'
import { useI18n } from '@/i18n'

const props = withDefaults(defineProps<{
  status?: ModelRuntimeStatus | null
  isActive?: boolean
  mode?: 'admin' | 'user'
  interactive?: boolean
  savingConfig?: boolean
  showReset?: boolean
  resetting?: boolean
  resetDisabled?: boolean
  resetTestId?: string
}>(), {
  status: null,
  isActive: true,
  mode: 'user',
  interactive: false,
  savingConfig: false,
  showReset: false,
  resetting: false,
  resetDisabled: false,
  resetTestId: undefined,
})

const emit = defineEmits<{
  'save-config': [config: ModelStatusBarConfig]
  reset: []
}>()

const LOOKBACK_PRESETS = [1, 3, 6, 12, 24] as const
const SEGMENT_PRESETS = [6, 12, 18, 24] as const

const { t } = useI18n()

const hoveredBucketIndex = ref<number | null>(null)
const popoverOpen = ref(false)
const draftLookbackHours = ref(6)
const draftSegments = ref(12)

const resolvedStatus = computed<ModelRuntimeStatus>(() => {
  if (props.status) return props.status
  const fallbackStatus: ModelRuntimeStatusValue = props.isActive ? 'healthy' : 'disabled'
  return {
    status: fallbackStatus,
    lookback_hours: 6,
    segments: 12,
    has_traffic: false,
    success_rate: null,
    avg_latency_ms: null,
    buckets: Array.from({ length: 12 }, () => ({
      status: fallbackStatus,
      from_unix_ms: 0,
      to_unix_ms: 0,
      has_traffic: false,
      success_rate: null,
      avg_latency_ms: null,
    })),
  }
})

const resolvedBuckets = computed<ModelStatusBucket[]>(() => {
  if (resolvedStatus.value.buckets.length > 0) {
    return resolvedStatus.value.buckets
  }
  const count = Math.max(4, Math.min(48, resolvedStatus.value.segments || 12))
  return Array.from({ length: count }, () => ({
    status: resolvedStatus.value.status,
    from_unix_ms: 0,
    to_unix_ms: 0,
    has_traffic: false,
    success_rate: null,
    avg_latency_ms: null,
  }))
})

const hoveredBucket = computed<ModelStatusBucket | null>(() => {
  if (hoveredBucketIndex.value === null) return null
  return resolvedBuckets.value[hoveredBucketIndex.value] ?? null
})

const statusLabel = computed(() => statusLabelFor(resolvedStatus.value.status))
const statusTextClass = computed(() => statusTextColorFor(resolvedStatus.value.status))

const statusDotClass = computed(() => {
  switch (resolvedStatus.value.status) {
    case 'healthy':
      return 'bg-emerald-500'
    case 'degraded':
      return 'bg-amber-500'
    case 'unhealthy':
      return 'bg-rose-500'
    case 'unavailable':
      return 'bg-rose-500/80'
    case 'disabled':
    case 'unknown':
    default:
      return 'bg-muted-foreground/50'
  }
})

const formattedOverallRate = computed(() => {
  if (
    resolvedStatus.value.status === 'disabled'
    || resolvedStatus.value.status === 'unavailable'
    || resolvedStatus.value.status === 'unknown'
    || !resolvedStatus.value.has_traffic
    || resolvedStatus.value.success_rate === null
  ) {
    return null
  }
  return formatRate(resolvedStatus.value.success_rate)
})

const adminUnavailableDetail = computed(() => {
  if (props.mode !== 'admin' || resolvedStatus.value.status !== 'unavailable') return null
  if (resolvedStatus.value.unavailable_reason === 'all_keys_circuit_open') {
    return t('models.status.unavailableAllKeysCircuitOpen')
  }
  return t('models.status.unavailableNoChannel')
})

const isDraftValid = computed(() => (
  Number.isInteger(draftLookbackHours.value)
  && draftLookbackHours.value >= 1
  && draftLookbackHours.value <= 168
  && Number.isInteger(draftSegments.value)
  && draftSegments.value >= 4
  && draftSegments.value <= 48
))

const perSegmentSummary = computed(() => {
  if (!isDraftValid.value) return t('models.status.configRangeError')
  const minutes = Math.round((draftLookbackHours.value * 60) / draftSegments.value)
  return t('models.status.perSegmentMinutes', { minutes: Math.max(1, minutes) })
})

watch(
  () => [resolvedStatus.value.lookback_hours, resolvedStatus.value.segments] as const,
  ([hours, segments]) => {
    if (!popoverOpen.value) {
      draftLookbackHours.value = hours
      draftSegments.value = segments
    }
  },
  { immediate: true },
)

function handlePopoverOpenChange(open: boolean) {
  popoverOpen.value = open
  if (open) {
    draftLookbackHours.value = resolvedStatus.value.lookback_hours
    draftSegments.value = resolvedStatus.value.segments
    hoveredBucketIndex.value = null
  }
}

function submitConfig() {
  if (!isDraftValid.value || props.savingConfig) return
  emit('save-config', {
    lookback_hours: draftLookbackHours.value,
    segments: draftSegments.value,
  })
  popoverOpen.value = false
}

function statusLabelFor(status: ModelRuntimeStatusValue): string {
  switch (status) {
    case 'healthy':
      return t('models.status.healthy')
    case 'degraded':
      return t('models.status.degraded')
    case 'unhealthy':
      return t('models.status.unhealthy')
    case 'unavailable':
      return t('models.status.unavailable')
    case 'unknown':
      return t('models.status.unknown')
    case 'disabled':
    default:
      return t('models.status.disabled')
  }
}

function statusTextColorFor(status: ModelRuntimeStatusValue): string {
  switch (status) {
    case 'healthy':
      return 'text-emerald-600 dark:text-emerald-400'
    case 'degraded':
      return 'text-amber-600 dark:text-amber-400'
    case 'unhealthy':
      return 'text-rose-600 dark:text-rose-400'
    case 'unavailable':
      return 'text-rose-600/90 dark:text-rose-400/90'
    case 'disabled':
    default:
      return 'text-muted-foreground'
  }
}

function bucketBarClass(status: ModelRuntimeStatusValue): string {
  switch (status) {
    case 'healthy':
      return 'bg-emerald-500/85 dark:bg-emerald-500/80'
    case 'degraded':
      return 'bg-amber-500'
    case 'unhealthy':
      return 'bg-rose-500'
    case 'unavailable':
      return 'bg-rose-500/25 dark:bg-rose-500/30'
    case 'disabled':
    default:
      return 'bg-muted-foreground/25'
  }
}

function formatRate(rate: number | null): string {
  if (rate === null || !Number.isFinite(rate)) return '-'
  const pct = rate * 100
  return pct >= 99.95 ? '100%' : `${pct.toFixed(1)}%`
}

function formatLatency(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)}s`
  return `${Math.round(ms)}ms`
}

function formatTime(unixMs: number): string {
  const date = new Date(unixMs)
  const hh = String(date.getHours()).padStart(2, '0')
  const mm = String(date.getMinutes()).padStart(2, '0')
  return `${hh}:${mm}`
}

function formatBucketRange(bucket: ModelStatusBucket): string {
  if (!bucket.from_unix_ms || !bucket.to_unix_ms) return '-'
  return `${formatTime(bucket.from_unix_ms)} - ${formatTime(bucket.to_unix_ms)}`
}
</script>
