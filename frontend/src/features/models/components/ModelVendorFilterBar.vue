<template>
  <div
    class="relative border-b border-border bg-card px-3 py-2 sm:px-5"
    data-testid="model-vendor-filter-bar"
  >
    <Button
      v-if="canScrollLeft"
      type="button"
      variant="outline"
      size="icon"
      class="absolute left-1.5 top-1/2 z-10 h-7 w-7 -translate-y-1/2 rounded-full bg-background shadow-sm"
      :title="t('ui.scrollLeft')"
      :aria-label="t('ui.scrollProvidersLeft')"
      @click="scrollBy(-260)"
    >
      <ChevronLeft class="h-4 w-4" />
    </Button>

    <div
      ref="scrollerRef"
      role="tablist"
      :aria-label="t('models.vendorFilter.ariaLabel')"
      class="flex items-center gap-1.5 overflow-x-auto py-0.5 scrollbar-hide"
      :class="{
        'pl-7': canScrollLeft,
        'pr-7': canScrollRight,
      }"
      @scroll="updateScrollState"
    >
      <!-- 全部模型 -->
      <button
        type="button"
        role="tab"
        :aria-selected="modelValue === ALL_MODEL_VENDOR_ID"
        :data-testid="`model-vendor-tab-${ALL_MODEL_VENDOR_ID}`"
        class="vendor-filter-tab group relative flex w-[78px] shrink-0 flex-col items-center gap-1 rounded-lg border px-2 py-1.5 transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
        :class="modelValue === ALL_MODEL_VENDOR_ID
          ? 'vendor-filter-tab--active'
          : 'border-transparent bg-transparent text-muted-foreground hover:bg-muted hover:text-foreground'"
        :title="`${t('models.vendorFilter.all')} (${totalCount})`"
        @click="selectVendor(ALL_MODEL_VENDOR_ID)"
      >
        <span
          class="absolute right-1.5 top-1 text-[10px] font-medium tabular-nums leading-none"
          :class="modelValue === ALL_MODEL_VENDOR_ID ? 'text-primary' : 'text-muted-foreground'"
        >
          {{ totalCount }}
        </span>
        <span class="flex h-6 w-6 items-center justify-center">
          <LayoutGrid class="h-4 w-4" />
        </span>
        <span class="w-full truncate text-center text-[11px] font-medium leading-tight">
          {{ t('models.vendorFilter.all') }}
        </span>
      </button>

      <!-- 各厂商 Logo 筛选卡片 -->
      <button
        v-for="group in groups"
        :key="group.id"
        type="button"
        role="tab"
        :aria-selected="modelValue === group.id"
        :data-testid="`model-vendor-tab-${group.id}`"
        class="vendor-filter-tab group relative flex w-[78px] shrink-0 flex-col items-center gap-1 rounded-lg border px-2 py-1.5 transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
        :class="modelValue === group.id
          ? 'vendor-filter-tab--active'
          : 'border-transparent bg-transparent text-muted-foreground hover:bg-muted hover:text-foreground'"
        :title="`${displayGroupName(group)} (${group.count})`"
        @click="toggleVendor(group.id)"
      >
        <span
          class="absolute right-1.5 top-1 text-[10px] font-medium tabular-nums leading-none"
          :class="modelValue === group.id ? 'text-primary' : 'text-muted-foreground'"
        >
          {{ group.count }}
        </span>
        <span class="flex h-6 w-6 items-center justify-center">
          <img
            v-if="group.logoId && !failedLogos.has(group.logoId)"
            :src="getProviderLogoUrl(group.logoId)"
            :alt="displayGroupName(group)"
            class="h-5 w-5 rounded object-contain dark:invert dark:brightness-90"
            @error="markLogoFailed(group.logoId)"
          >
          <Boxes
            v-else-if="group.id === OTHER_MODEL_VENDOR_ID"
            class="h-4 w-4"
          />
          <span
            v-else
            class="flex h-5 w-5 items-center justify-center rounded bg-muted text-[11px] font-semibold uppercase text-foreground"
          >
            {{ displayGroupName(group).slice(0, 1) }}
          </span>
        </span>
        <span class="w-full truncate text-center text-[11px] font-medium leading-tight">
          {{ displayGroupName(group) }}
        </span>
      </button>
    </div>

    <Button
      v-if="canScrollRight"
      type="button"
      variant="outline"
      size="icon"
      class="absolute right-1.5 top-1/2 z-10 h-7 w-7 -translate-y-1/2 rounded-full bg-background shadow-sm"
      :title="t('ui.scrollRight')"
      :aria-label="t('ui.scrollProvidersRight')"
      @click="scrollBy(260)"
    >
      <ChevronRight class="h-4 w-4" />
    </Button>
  </div>
</template>

<script setup lang="ts">
import { nextTick, onMounted, onUnmounted, reactive, ref, watch } from 'vue'
import { Boxes, ChevronLeft, ChevronRight, LayoutGrid } from 'lucide-vue-next'
import { Button } from '@/components/ui'
import { getProviderLogoUrl } from '@/api/models-dev'
import { useI18n } from '@/i18n'
import {
  ALL_MODEL_VENDOR_ID,
  OTHER_MODEL_VENDOR_ID,
  type ModelVendorGroup,
} from '../utils/modelVendorFilter'

const props = defineProps<{
  modelValue: string
  groups: ModelVendorGroup[]
  totalCount: number
}>()

const emit = defineEmits<{
  'update:modelValue': [value: string]
}>()

const { t } = useI18n()

const scrollerRef = ref<HTMLElement | null>(null)
const canScrollLeft = ref(false)
const canScrollRight = ref(false)
const failedLogos = reactive(new Set<string>())

let resizeObserver: ResizeObserver | null = null

function displayGroupName(group: ModelVendorGroup): string {
  return group.id === OTHER_MODEL_VENDOR_ID
    ? t('models.vendorFilter.other')
    : group.name
}

function markLogoFailed(logoId: string | null) {
  if (logoId) failedLogos.add(logoId)
}

function selectVendor(vendorId: string) {
  emit('update:modelValue', vendorId)
}

function toggleVendor(vendorId: string) {
  emit('update:modelValue', props.modelValue === vendorId ? ALL_MODEL_VENDOR_ID : vendorId)
}

function updateScrollState() {
  const el = scrollerRef.value
  if (!el) {
    canScrollLeft.value = false
    canScrollRight.value = false
    return
  }
  canScrollLeft.value = el.scrollLeft > 4
  canScrollRight.value = el.scrollLeft + el.clientWidth < el.scrollWidth - 4
}

function scrollBy(delta: number) {
  scrollerRef.value?.scrollBy({ left: delta, behavior: 'smooth' })
}

watch(() => props.groups.length, () => {
  void nextTick(updateScrollState)
})

onMounted(() => {
  void nextTick(updateScrollState)
  if (typeof ResizeObserver !== 'undefined' && scrollerRef.value) {
    resizeObserver = new ResizeObserver(updateScrollState)
    resizeObserver.observe(scrollerRef.value)
  }
})

onUnmounted(() => {
  resizeObserver?.disconnect()
  resizeObserver = null
})
</script>

<style scoped>
.vendor-filter-tab--active {
  border-color: color-mix(in oklch, var(--primary) 42%, transparent);
  background-color: color-mix(in oklch, var(--primary) 10%, transparent);
  color: var(--primary);
}
</style>
