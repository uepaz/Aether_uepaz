<template>
  <span class="grid grid-cols-[minmax(0,4fr)_0.5rem_minmax(0,5fr)] items-baseline gap-x-px whitespace-nowrap">
    <span class="justify-self-end"><slot name="left">{{ left }}</slot></span>
    <span class="justify-self-center">{{ compact ? '/' : ' / ' }}</span>
    <span class="justify-self-start"><slot name="right">{{ right }}</slot></span>
  </span>
</template>

<script setup lang="ts">
defineProps<{ left?: string; right?: string; compact?: boolean }>()
</script>
