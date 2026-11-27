<template>
  <div
    class="grid items-baseline gap-y-0.5 whitespace-nowrap text-xs tabular-nums"
    :class="showLabels ? 'grid-cols-[max-content_8rem] gap-x-1' : 'w-full'"
    data-usage-timing
  >
    <UsageTimingPair
      v-if="showLabels"
      class="text-[11px] text-muted-foreground"
      :left="t('ui.firstToken')"
      :right="t('ui.totalTime')"
    />
    <UsageTimingPair :left="formatRecordDurationSeconds(recordFirstOutputMs(record))">
      <template #right>
        <ConfirmedElapsedTime
          v-if="active && record.stream_timing?.total_ms == null"
          :key="record.id"
          :confirmed-ms="record.stream_timing?.confirmed_elapsed_ms"
          class="text-primary"
        />
        <span v-else :class="{ 'text-primary': active }">{{ formatRecordDurationSeconds(recordTotalMs(record)) }}</span>
      </template>
    </UsageTimingPair>
    <UsageTimingPair
      v-if="showLabels"
      class="text-[11px] text-muted-foreground"
      :left="t('ui.upload')"
      :right="t('ui.outputSpeed')"
    />
    <UsageTimingPair
      compact
      class="text-muted-foreground"
      :left="formatRecordDurationSeconds(recordUploadMs(record))"
      :right="active ? '—' : formatMeasuredOutputRate(record)"
    />
  </div>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import { useI18n } from '@/i18n'
import type { UsageRecord } from '../types'
import { formatMeasuredOutputRate } from '../performance'
import { formatRecordDurationSeconds, getDisplayStatus, recordFirstOutputMs, recordTotalMs, recordUploadMs } from '../utils/usageRecordDisplay'
import ConfirmedElapsedTime from './ConfirmedElapsedTime.vue'
import UsageTimingPair from './UsageTimingPair.vue'

const props = defineProps<{ record: UsageRecord; showLabels?: boolean }>()
const { t } = useI18n()
const status = computed(() => getDisplayStatus(props.record))
const active = computed(() => status.value === 'pending' || status.value === 'streaming')
</script>
