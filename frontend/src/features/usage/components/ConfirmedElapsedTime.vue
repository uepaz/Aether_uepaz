<template>
  <span>{{ formatRecordDurationSeconds(displayedMs) }}</span>
</template>

<script setup lang="ts">
import { onBeforeUnmount, ref, watch } from 'vue'
import { formatRecordDurationSeconds } from '../utils/usageRecordDisplay'

const props = defineProps<{ confirmedMs?: number | null }>()
const displayedMs = ref<number>()
// Catch up within one second even after a missed poll or a long gap between milestones.
const maxTransitionMs = 1000
let lastConfirmedMs = -1
let frame: number | undefined

function stopAnimation() {
  if (frame !== undefined) cancelAnimationFrame(frame)
  frame = undefined
}

watch(() => props.confirmedMs, target => {
  if (target == null || !Number.isSafeInteger(target) || target <= lastConfirmedMs) return
  lastConfirmedMs = target
  stopAnimation()
  const from = displayedMs.value
  if (from == null || document.hidden || window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
    displayedMs.value = target
    return
  }

  const distance = target - from
  const duration = Math.min(distance, maxTransitionMs)
  const start = performance.now()
  const advance = () => {
    const fraction = Math.min((performance.now() - start) / duration, 1)
    displayedMs.value = target - distance * (1 - fraction)
    frame = fraction < 1 ? requestAnimationFrame(advance) : undefined
  }
  frame = requestAnimationFrame(advance)
}, { immediate: true })

onBeforeUnmount(stopAnimation)
</script>
